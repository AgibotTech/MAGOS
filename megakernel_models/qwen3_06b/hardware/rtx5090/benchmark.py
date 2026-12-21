"""Measure the RTX 5090 Qwen full-logit decode and compare candidate queues."""
import argparse
from datetime import datetime
from megakernel_models import Asset, inputs
import json
import random
import statistics

from agent.paths import BUILD, resolve, local_runtime
from megakernel_models.metrics import batch_stats, logits_stats, mbu, relative_score


def output_paths(value):
    """An explicit .json is the report; tensors live in its sibling stem folder."""
    path = resolve(value)
    return (path, path.with_suffix('')) if path.suffix == '.json' else (path/'results.json',path)


class Evaluator:
    """One loaded model, reusable HF input states, one shared plan per evaluation."""
    def __init__(self, asset, model=None, warmup=3, repeats=31, rounds=5):
        local_runtime()  # Must precede torch/CuTe and model imports.
        import torch
        self.torch = torch
        self.asset = resolve(asset)
        target = Asset(self.asset)
        self.config = target.config
        self.contexts = tuple(self.config['contexts'])
        self.batch = int(self.config.get('batch',1))
        if not self.contexts or warmup<0 or repeats<1 or rounds<1:
            raise ValueError('contexts, repeats and rounds must be nonempty/positive')
        self.warmup, self.repeats, self.rounds = warmup, repeats, rounds
        self.cosine_min = self.config.get('numerical',{}).get('cosine_min',.999)
        self.model_name = self.config['model']
        self.model_path = resolve(model) if model else target.checkpoint
        torch.set_num_threads(8)
        torch.manual_seed(0)
        # Matches the prior measured runner; record the HF backend actually loaded.
        torch.backends.cuda.enable_cudnn_sdp(False)
        self.engine = target.load(self.model_path, timing="off")
        plan = json.loads((self.asset/'plan.json').read_text())
        self.baseline_queues = plan['queues'] if isinstance(plan,dict) else plan
        self.baseline_device = self.engine.queues()
        from importlib.metadata import version, PackageNotFoundError
        def package(name):
            try:
                return version(name)
            except PackageNotFoundError:
                return None
        self.environment = dict(torch=torch.__version__,cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability(0)),
            cutlass_dsl=package('nvidia-cutlass-dsl'),transformers=package('transformers'),
            cuda_python=package('cuda-python'))
        fixture = self.asset / 'baselines/inputs.json'
        self.input_tokens = inputs(self.asset) if fixture.is_file() else {}
        self.states = {}
        self.last_outputs = {}

    def _views(self):
        """Batch1-shaped KV views, one per request."""
        engine = self.engine
        if self.batch == 1:
            return [engine.bufs]
        return [engine.request_buffers(r) for r in range(self.batch)]

    def _fixture_token(self, context, request, greedy):
        """Forced decode token of one request, or its own greedy token.

        A batch1 fixture holds one integer per context; a batched fixture holds
        one per request. Without a fixture every request decodes what its own
        prefill predicted.
        """
        fixture = self.input_tokens.get(str(context))
        if fixture is None:
            return greedy
        if isinstance(fixture, dict):
            fixture = fixture['tokens']
        if isinstance(fixture, list):
            if len(fixture) != self.batch:
                raise ValueError(f'fixture for context {context} has {len(fixture)} tokens, '
                                 f'but this asset runs batch {self.batch}')
            return int(fixture[request])
        # Scalar fixture: it names request 0 only, the batch1 prompt.
        return int(fixture) if request == 0 else greedy

    def _stats(self, actual, reference):
        return logits_stats(actual, reference) if self.batch == 1 else batch_stats(actual, reference)

    def _restore(self, state):
        pos = state['context']
        for view, k, v in zip(self._views(), state['k'], state['v']):
            view.k_cache[:,:,:pos].copy_(k)
            view.v_cache[:,:,:pos].copy_(v)
            view.k_cache[:,:,pos].zero_()
            view.v_cache[:,:,pos].zero_()
        b = self.engine.bufs
        b.logits.fill_(float('nan'))
        b.pos.fill_(pos)

    def _capture(self, state, queues):
        """Capture embedding copy, counter reset and full model; stage position outside."""
        torch, engine = self.torch, self.engine
        self._restore(state)
        token = state['decode_input_token']
        if self.batch > 1:
            # The captured gather reads this storage on every replay: keep it in the state.
            if 'token_ids' not in state:
                state['token_ids'] = torch.tensor(token, dtype=torch.long, device=engine.bufs.hidden.device)
            token = state['token_ids']

        def forward():
            engine.bufs.hidden.copy_(engine.embed[token])
            engine.run(queues=queues)

        with torch.inference_mode():
            for _ in range(max(1,self.warmup)):
                forward()
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                forward()
            torch.cuda.current_stream().wait_stream(stream)
            graph.replay()
            torch.cuda.synchronize()
            output = engine.bufs.logits.clone()
        return graph, output

    def _prepare(self):
        if self.states:
            return
        from megakernel_models.baselines import prompt_ids
        from megakernel_models.engine import prefill_shared, shared_reference_step

        torch, engine = self.torch, self.engine
        with torch.inference_mode():
            for context in self.contexts:
                prompts, tokens, ks, vs, refs = [], [], [], [], []
                # Request r reads the benchmark text from token offset 3r, so the
                # batch holds distinct prompts; request 0 is exactly the batch1 prompt.
                for r, view in enumerate(self._views()):
                    fixture = self.input_tokens.get(str(context))
                    if isinstance(fixture, dict):
                        ids = fixture['prompts'][r]
                        if len(ids) != context:
                            raise ValueError(f'Invalid prompt length at context {context}, request {r}')
                    else:
                        ids = prompt_ids(engine.tokenizer, context, r)
                    greedy = prefill_shared(engine.model, view, ids)
                    token = self._fixture_token(context, r, greedy)
                    ks.append(view.k_cache[:,:,:context].clone())
                    vs.append(view.v_cache[:,:,:context].clone())
                    # HF writes the next row; _restore clears it before every run.
                    refs.append(shared_reference_step(engine.model, view, token, context).clone())
                    prompts.append(ids); tokens.append(token)
                one = self.batch == 1
                state = dict(context=context, prompt_ids=prompts[0] if one else prompts,
                             decode_input_token=tokens[0] if one else tokens, k=ks, v=vs,
                             hf_logits=refs[0] if one else torch.stack(refs))
                graph, output = self._capture(state,self.baseline_device)
                state.update(baseline_graph=graph, baseline_logits=output,
                             baseline_vs_hf=self._stats(output,state['hf_logits']))
                self.states[context] = state

    def _measure(self, state, graph):
        torch = self.torch
        self._restore(state)
        for _ in range(self.warmup):
            graph.replay()
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(self.repeats)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(self.repeats)]
        for start,end in zip(starts,ends):
            start.record(); graph.replay(); end.record()
        torch.cuda.synchronize()
        check = self._stats(self.engine.bufs.logits,state['baseline_logits'])
        if not check['finite'] or check['cosine']<self.cosine_min:
            raise ValueError(f"repeated decode differs at context {state['context']}: {check}")
        return [start.elapsed_time(end)*1000 for start,end in zip(starts,ends)]

    def compare_plan(self, queues):
        self._prepare()
        torch = self.torch
        # queues() checks actual tasks, dependencies and worker count, then encodes.
        candidate_device = self.engine.queues(queues)
        graphs, logits = {}, {}
        self.last_outputs = {}
        with torch.inference_mode():
            for context,state in self.states.items():
                graph, output = self._capture(state,candidate_device)
                own = self._stats(output,state['baseline_logits'])
                hf = self._stats(output,state['hf_logits'])
                logits[str(context)] = dict(candidate_vs_asset=own, candidate_vs_hf=hf,
                    asset_vs_hf=state['baseline_vs_hf'],
                    candidate_vs_asset_passed=own['finite'] and own['cosine']>=self.cosine_min,
                    hf_passed=hf['finite'] and hf['cosine']>=self.cosine_min)
                if not logits[str(context)]['candidate_vs_asset_passed']:
                    raise ValueError(f'candidate logits differ at context {context}: {own}')
                graphs[context] = graph
                self.last_outputs[context] = output
            samples = {c:dict(baseline=[],candidate=[]) for c in self.contexts}
            rng = random.Random(0)
            order_log = []
            for rnd in range(self.rounds):
                contexts = list(self.contexts); rng.shuffle(contexts)
                for i,context in enumerate(contexts):
                    state = self.states[context]
                    order = ['baseline','candidate'] if (rnd+i)%2==0 else ['candidate','baseline']
                    order_log.append(dict(round=rnd,context=context,order=order))
                    for label in order:
                        graph = state['baseline_graph'] if label=='baseline' else graphs[context]
                        samples[context][label].append(self._measure(state,graph))
            cases = []
            for context in self.contexts:
                raw = samples[context]
                baseline = statistics.median(statistics.median(x) for x in raw['baseline'])
                candidate = statistics.median(statistics.median(x) for x in raw['candidate'])
                cases.append(dict(context=context, baseline_gpu_decode_us=baseline,
                    candidate_gpu_decode_us=candidate, latency_ratio=candidate/baseline,
                    mbu=mbu(self.config['accounting'], context, candidate,
                            self.config['accounting']['bandwidth_gbps'], self.batch), samples_us=raw,
                    decode_input_token=self.states[context]['decode_input_token'],
                    prompt_ids=self.states[context]['prompt_ids']))
        return dict(score=relative_score(cases), cases=cases, logits=logits, environment=self.environment,
            batch=self.batch,
            score_definition='geometric mean candidate / asset latency across all contexts; lower is better',
            scope='fixed_position_gpu_decode_to_full_logits; embedding and counter reset included',
            tpot_us=None, detailed_trace=False, same_plan_all_contexts=True,
            measurement_order=order_log, warmup=self.warmup, rounds=self.rounds,repeats=self.repeats,
            hf_attention_backend=getattr(self.engine.model.config,'_attn_implementation',None),
            cudnn_sdpa=False, hf_note='HF comparison is independent; known long-context failure is not waived.')


def plan_evaluator(asset, model, cfg):
    return Evaluator(asset, model=model, warmup=3, repeats=7, rounds=1).compare_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset',required=True)
    parser.add_argument('--model')
    parser.add_argument('--plan',help='Optional replacement plan JSON; the asset is still the comparison baseline')
    parser.add_argument('--output')
    parser.add_argument('--warmup',type=int,default=3)
    parser.add_argument('--repeats',type=int,default=31)
    parser.add_argument('--rounds',type=int,default=5)
    args = parser.parse_args()
    local_runtime()
    requested = args.output or BUILD/'evaluate'/datetime.now().strftime('%Y%m%d_%H%M%S')
    report, output = output_paths(requested)
    if report.exists():
        raise FileExistsError(report)
    output.mkdir(parents=True,exist_ok=False)
    evaluator = Evaluator(args.asset,args.model,args.warmup,args.repeats,args.rounds)
    plan = json.loads(resolve(args.plan).read_text()) if args.plan else evaluator.baseline_queues
    queues = plan['queues'] if isinstance(plan,dict) else plan
    (output/'plan.json').write_text(json.dumps({'queues':queues})+'\n')
    result = evaluator.compare_plan(queues)
    for context,tensor in evaluator.last_outputs.items():
        evaluator.torch.save(tensor.detach().cpu(),output/f'logits_context{context}.pt')
        evaluator.torch.save(evaluator.states[context]['hf_logits'].detach().cpu(),output/f'hf_logits_context{context}.pt')
    print(json.dumps(dict(score=result['score'],cases=[{k:c[k] for k in ['context','candidate_gpu_decode_us','baseline_gpu_decode_us','mbu']} for c in result['cases']]),indent=2))
    report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(report)


if __name__=='__main__':
    main()
