"""Compare two consecutive decode steps and their KV writes to Hazy CUDA or HF SDPA."""
import argparse
import json
import sys
from pathlib import Path

from megakernel_models import inputs as load_inputs
from agent.paths import BUILD, local_runtime

ROOT = local_runtime()

import torch
import yaml

from megakernel_models.metrics import logits_stats
from ..benchmark import SOURCE, compare, revision


def hf_steps(model, prefix, token):
    """Use HF's own prefill and cache, interleaving the two RoPE halves for comparison."""
    from megakernel_models.buffers import layer_kv
    from megakernel_models.engine import forward

    cache = forward(model, prefix).past_key_values
    steps = []
    for _ in range(2):
        logits = forward(model, token, cache=cache).logits[:, -1]
        layers = [layer_kv(cache, i) for i in range(model.config.num_hidden_layers)]
        key, value = (torch.stack([t[:, :, -1] for t in tensors]) for tensors in zip(*layers))
        key = key.unflatten(-1, (2, -1)).transpose(-2, -1).flatten(-2)
        steps.append((logits, key, value))
        token = logits.argmax().reshape(1, 1)
    return steps


@torch.inference_mode()
def verify(asset, model_path, binary_dir, backend="hazy-port", *, reference="hazy", repeats=1):
    if repeats < 1:
        raise ValueError("Expected at least one two-step comparison")
    sys.path.insert(0, str(SOURCE))
    from megakernels.dispatch import make_mk_interpreter, make_schedule_builder
    from megakernels.llama import LlamaForCausalLM
    from megakernels.model_types import BatchState, ExtraModelConfig
    from megakernels.scheduler import assign_to_sms, tensorize_instructions

    config = yaml.safe_load((asset / "config.yaml").read_text())
    inputs = load_inputs(asset)
    extra = ExtraModelConfig(interleave_rope=True, max_batch_size=1, max_len_override=config["max_seq"])
    model = LlamaForCausalLM.from_pretrained(str(model_path), extra_config=extra, device="cuda:0")
    schedule = make_schedule_builder("latency").build(model)
    globs = schedule.globs
    tensorize_instructions(globs, assign_to_sms("rr", schedule=schedule))
    if reference == "hf":
        from megakernel_models import load_safetensors
        hf = load_safetensors(model_path, device="cuda", attn_implementation="sdpa")
    else:
        hazy = make_mk_interpreter("latency", binary_dir)
    if backend == "hazy-port":
        from .hazy.engine import Engine
        plan_asset = Path(__file__).with_name("hazy")
    else:
        from .engine import Engine
        plan_asset = asset
    port = Engine(globs, plan_asset)
    identical = torch.equal(port.instructions, globs.instructions)
    if backend == "hazy-port" and not identical:
        raise ValueError("The asset instruction tensor differs from the upstream Hazy RR stream")

    def decode(position, token, launch, prepare=None):
        globs.pos_id = position
        if prepare is not None:
            prepare()
        else:
            hidden = model.model.embed_tokens(BatchState(input_ids=token)).hidden_states
            globs.hidden_states.copy_(hidden.reshape_as(globs.hidden_states))
            globs.barriers.zero_()
        globs.logits.fill_(float("nan"))
        launch()
        return (globs.logits.clone(), globs.k_cache[:, :, position].clone(),
                globs.v_cache[:, :, position].clone())

    cases = []
    for ctx in config["contexts"]:
        case = inputs[str(ctx)]
        prefix = torch.tensor(case["prompts"], device="cuda")
        token = torch.tensor(case["tokens"], device="cuda").reshape(1, 1)
        model.model(BatchState(input_ids=prefix, position_ids=torch.arange(ctx, device="cuda")[None]))
        # Preserve precisely the same prefilled state for both two-token trajectories.
        caches = (globs.k_cache, globs.v_cache)
        prefix_kv = [cache[:, :, :ctx].clone() for cache in caches]
        next_token = torch.empty_like(token)
        prepare = (None, None)
        if hasattr(port, "bind_prepare"):
            prepare = tuple(port.bind_prepare(model.model.embed_tokens.embed_tokens.weight, t)
                            for t in (token, next_token))

        def trajectory(launch, *, upstream=False):
            for cache in caches:
                cache[:, :, ctx:ctx + 2].zero_()
            for activation in (globs.post_ln_rope_q, globs.attn_out, globs.silu_out):
                activation.zero_()
            first = decode(ctx, token, launch, None if upstream else prepare[0])
            if upstream:
                next_token.copy_(first[0].argmax().reshape(1, 1))
            second = decode(ctx + 1, next_token, launch, None if upstream else prepare[1])
            if any(not torch.equal(cache[:, :, ctx], appended)
                   for cache, appended in zip(caches, first[1:])):
                raise ValueError(f"Second decode modified the first KV write at context {ctx}")
            if any(not torch.equal(cache[:, :, :ctx], saved)
                   for cache, saved in zip(caches, prefix_kv)):
                raise ValueError(f"Decode modified the prefilled KV prefix at context {ctx}")
            return first, second

        if reference == "hf":
            expected = hf_steps(hf, prefix, token)
            next_token.copy_(expected[0][0].argmax().reshape(1, 1))
        for trial in range(repeats):
            if reference == "hazy":
                expected = trajectory(lambda: hazy.interpret(globs), upstream=True)
            for step, (ref, actual) in enumerate(zip(expected, trajectory(port.run))):
                quality = compare(actual[0], ref[0])
                row = dict(context=ctx, position=ctx + step,
                           input_token=int((token if step == 0 else next_token).item()), logits=quality)
                for label, a, r in zip(("key", "value"), actual[1:], ref[1:]):
                    # Measure every layer separately so a single incorrect layer cannot be hidden.
                    layers = [logits_stats(x, y) for x, y in zip(a, r)]
                    finite = all(x["finite"] for x in layers)
                    row[label] = dict(finite=finite,
                                      min_layer_cosine=min(x["cosine"] for x in layers) if finite else None,
                                      max_abs=max(x["max_abs"] for x in layers) if finite else None,
                                      max_layer_rmse=max(x["rmse"] for x in layers) if finite else None)
                if repeats > 1:
                    row["trial"] = trial
                cases.append(row)
    props = torch.cuda.get_device_properties(globs.logits.device)
    return dict(gpu=props.name, upstream_commit=revision(SOURCE),
                instruction_tensor_shape=list(port.instructions.shape),
                reference=reference, repeats=repeats, backend=backend,
                identical_instruction_words=identical, prefix_kv_unchanged=True, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hazy-port", "megakernel"), default="hazy-port")
    parser.add_argument("--reference", choices=("hazy", "hf"), default="hazy")
    parser.add_argument("--repeats", type=int, default=1, help="Two-step trajectories per context")
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--binary-dir", type=Path, default=BUILD / "h100/hazy")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.asset, args.model, args.binary_dir, args.backend,
                    reference=args.reference, repeats=args.repeats)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    threshold = yaml.safe_load((args.asset / "config.yaml").read_text())["numerical"]["cosine_min"]
    for row in report["cases"]:
        q = row["logits"]
        if not (q["finite"] and q["cosine"] >= threshold and q["actual_top1"] == q["reference_top1"]
                and all(row[k]["finite"] and row[k]["min_layer_cosine"] >= threshold for k in ("key", "value"))):
            raise SystemExit(f"State comparison failed at position {row['position']}: {row}")
    print(f"Verified {len(report['cases'])} decode steps. Measurements in {args.output}")
