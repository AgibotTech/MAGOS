"""Validate full logits and time fixed-state decode using the batch-specific plan."""
from .quality import assess

from pathlib import Path
import argparse
import json
import os
import statistics
import time

from agent.paths import local_runtime
from megakernel_models.metrics import aggregate_stats, mbu, useful_bytes
from megakernel_models.baselines import repo_relative
from megakernel_models import Asset

ROOT = local_runtime()
import torch, transformers
from megakernel_models.engine import prefill, reference_step


def write(p, v):
    t = p.with_suffix(p.suffix + ".partial")
    t.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")
    t.replace(p)


def stats(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:
        return dict(
            finite=False, cosine=None, max_abs=None, rmse=None, top1_match=False
        )
    return dict(
        finite=True,
        cosine=float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
        max_abs=float((a - b).abs().max()),
        rmse=float((a - b).square().mean().sqrt()),
        top1_match=bool(a.argmax() == b.argmax()),
        mk_top1=int(a.argmax()),
        hf_top1=int(b.argmax()),
        hf_token_in_mk_max=bool(a[b.argmax()] == a.max()),
        mk_token_in_hf_max=bool(b[a.argmax()] == b.max()),
    )


@torch.inference_mode()
def context_run(e, ctx, args):
    caches = []
    refs = []
    case = args.target.inputs(ctx)
    prompts, tokens = case["prompts"], case["tokens"]
    for r, (ids, token) in enumerate(zip(prompts, tokens)):
        cache, _ = prefill(e.model, ids, last_only=False)
        reference = reference_step(e.model, cache, token).cpu()
        e._sync_one(r, cache)
        caches.append([(cache.layers[i].keys[0].cpu(), cache.layers[i].values[0].cpu())
                       for i in e.dims.full_layers])
        del cache
        refs.append(reference)
        print(f"prefill ctx={ctx} request={r} token={token}", flush=True)
    reference = torch.stack(refs)
    initial_conv = e.bufs.conv_state.clone()
    initial_rec = e.bufs.rec_state.clone()
    initial_hidden = e.embed[torch.tensor(tokens, device="cuda")].clone()

    def restore():
        e.bufs.conv_state.copy_(initial_conv)
        e.bufs.rec_state.copy_(initial_rec)
        e.bufs.k_cache[:, :, :, ctx].zero_()
        e.bufs.v_cache[:, :, :, ctx].zero_()
        e.bufs.hidden.copy_(initial_hidden)
        e.bufs.pos.fill_(ctx)

    def history():
        for r, cache in enumerate(caches):
            for slot, layer in enumerate(e.dims.full_layers):
                assert torch.equal(
                    e.bufs.k_cache[r, slot, :, :ctx], cache[slot][0].to(e.bufs.k_cache.device)
                ), (r, layer, "K")
                assert torch.equal(
                    e.bufs.v_cache[r, slot, :, :ctx], cache[slot][1].to(e.bufs.v_cache.device)
                ), (r, layer, "V")

    restore()
    e.run()
    torch.cuda.synchronize()
    candidate = e.bufs.logits.cpu().clone()
    post_conv = e.bufs.conv_state.clone()
    post_rec = e.bufs.rec_state.clone()
    history()
    numerical = [stats(a, b) for a, b in zip(candidate, reference)]
    quality = assess(numerical, batch=e.batch, context=ctx, policy=args.quality_policy)
    raw = args.out / f"context{ctx}.pt"
    result = dict(
        context=ctx,
        numerics=dict(aggregate_stats(numerical), requests=numerical),
        raw_file=raw.name,
        numerical_pass=all(n["finite"] for n in numerical),
        historical_kv_unchanged=True,
    )
    result["quality_diagnostic"] = quality
    # Replay is checked even on a numerical failure, and its failure is retained.
    restore()
    e.run()
    torch.cuda.synchronize()
    result["restored_replay_equal"] = torch.equal(e.bufs.logits.cpu(), candidate)
    result["post_state_replay_equal"] = bool(
        torch.equal(e.bufs.conv_state, post_conv)
        and torch.equal(e.bufs.rec_state, post_rec)
    )
    replay = e.bufs.logits.cpu().clone()
    torch.save(
        dict(
            candidate=candidate,
            reference=reference,
            replay_candidate=replay,
            prompt_ids=prompts,
            decode_input_tokens=tokens,
            context=ctx,
            plan=repo_relative(e.plan_source) if Path(e.plan_source).is_absolute() else e.plan_source,
        ),
        raw,
    )
    if args.save_state:
        torch.save(
            dict(
                first_conv=post_conv.cpu(),
                replay_conv=e.bufs.conv_state.cpu(),
                first_recurrent=post_rec.cpu(),
                replay_recurrent=e.bufs.rec_state.cpu(),
            ),
            args.out / f"context{ctx}-states.pt",
        )
    if not result["numerical_pass"]:
        result["timing_skipped"] = "nonfinite logits"
        return result
    assert result["restored_replay_equal"] and result["post_state_replay_equal"]
    for _ in range(args.warmup):
        restore()
        e.run()
    torch.cuda.synchronize()
    rounds = []
    indices = sorted({0, args.repeats // 2, args.repeats - 1})
    checks = torch.empty(
        (len(indices), *candidate.shape), device="cuda", dtype=e.bufs.logits.dtype
    )
    for _ in range(args.rounds):
        starts = [torch.cuda.Event(enable_timing=True) for i in range(args.repeats)]
        ends = [torch.cuda.Event(enable_timing=True) for i in range(args.repeats)]
        for i, (s, t) in enumerate(zip(starts, ends)):
            restore()
            s.record()
            e.run()
            t.record()
            if i in indices:
                checks[indices.index(i)].copy_(e.bufs.logits)
        torch.cuda.synchronize()
        assert all(torch.equal(v, candidate) for v in checks.cpu())
        assert torch.equal(e.bufs.conv_state, post_conv)
        assert torch.equal(e.bufs.rec_state, post_rec)
        history()
        rounds.append([s.elapsed_time(t) * 1000 for s, t in zip(starts, ends)])
    result.update(
        samples_us=rounds,
        gpu_decode_us=statistics.median(statistics.median(r) for r in rounds),
        checked_sample_indices=indices,
        trace="OFF",
        timing_scope="counter reset + full hybrid decode; embedding/position/conv/recurrent/current-KV restoration before every start event; state copies warm cache",
    )
    return result


def plan_evaluator(asset, model, cfg):
    """Measure queue changes with the published hybrid-state restore and timing boundary."""
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from megakernel_models.metrics import batch_stats, relative_score

    os.environ.setdefault("MK_HARDWARE", "h100")
    os.environ.setdefault("CUTE_DSL_ARCH", "sm_90a")
    torch.set_num_threads(8)
    torch.manual_seed(0)
    torch.backends.cuda.enable_cudnn_sdp(False)
    target = Asset(asset)
    engine = target.load(model)
    baseline = {}

    def evaluate(queues):
        engine.use_plan(queues=queues)
        cases = []
        for ctx in cfg["contexts"]:
            with TemporaryDirectory() as out:
                args = SimpleNamespace(target=target, out=Path(out), warmup=3, rounds=1, repeats=7,
                                       quality_policy=None, save_state=False)
                row = context_run(engine, ctx, args)
                if not row["numerical_pass"]:
                    raise ValueError(f"nonfinite logits at context {ctx}")
                logits = torch.load(args.out / row["raw_file"], weights_only=True)["candidate"]
            elapsed = row["gpu_decode_us"]
            if ctx not in baseline:
                baseline[ctx] = (elapsed, logits)
            base_us, reference = baseline[ctx]
            check = batch_stats(logits, reference)
            if not check["finite"] or check["cosine"] < cfg["numerical"].get("cosine_min", .999):
                raise ValueError(f"candidate vs baseline at context {ctx}: {check}")
            cases.append(dict(context=ctx, baseline_gpu_decode_us=base_us, candidate_gpu_decode_us=elapsed,
                              mbu=mbu(cfg["accounting"], ctx, elapsed, cfg["accounting"]["bandwidth_gbps"], cfg["batch"]),
                              samples_us=row["samples_us"], vs_baseline=check, vs_hf=row["numerics"],
                              logits_replay=row["restored_replay_equal"], state_replay=row["post_state_replay_equal"]))
        return dict(score=relative_score(cases), cases=cases)

    return evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--save-state", action="store_true")
    p.add_argument("--asset", type=Path, required=True)
    p.add_argument("--contexts", default="16,128,1024,8192")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=31)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--quality-policy", type=Path, default=None)
    a = p.parse_args()
    a.target = target = Asset(a.asset)
    cfg, batch = target.config, target.batch
    if min(a.rounds, a.repeats, a.warmup) < 1:
        p.error("rounds/repeats/warmup must be positive")
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    torch.manual_seed(0)
    torch.backends.cuda.enable_cudnn_sdp(False)
    contexts = list(map(int, a.contexts.split(",")))
    assert all(c in cfg["contexts"] for c in contexts)
    report = dict(
        started_at=time.time(),
        model=target.model,
        hardware=target.hardware,
        weight_layout=cfg.get("weight_layout", "original checkpoint"),
        batch=batch,
        max_seq=cfg["max_seq"],
        contexts=contexts,
        same_plan_all_contexts=True,
        implementation=repo_relative(target.path),
        engine="megakernel",
        plan="plan.json",
        implementation_module=target.backend + ".engine",
        serving=dict(
            ttft_ms=None,
            tpot_ms=None,
            note="Not measured; replay timing is not serving TPOT",
        ),
        results=[],
        environment=dict(
            torch=torch.__version__,
            transformers=transformers.__version__,
            cuda=torch.version.cuda,
        ),
    )
    write(a.out / "results.json", report)
    print(json.dumps(report["environment"]), flush=True)
    e = target.load(a.model)
    for k in (
        "consumer_warps",
        "instruction_slots",
        "page_bytes",
        "num_pages",
        "scratch_bytes",
    ):
        assert getattr(e.cfg, k) == cfg["runtime"][k], k
    assert e.n_sm == cfg["workers"]
    e.prepare()
    torch.cuda.synchronize()
    report.update(
        compiled_at=time.time(),
        smem_bytes=e.cfg.smem_bytes,
        weight_address_table_bytes=e.bufs.weight_addresses.nbytes,
        hf_attention_implementation=e.model.config._attn_implementation,
    )
    if os.environ.get("CUTE_DSL_KEEP"):
        import shutil

        dump = a.out / "compiled_off"
        dump.mkdir(exist_ok=True)
        for artifact in Path(os.environ["CUTE_DSL_DUMP_DIR"]).glob("*"):
            if artifact.is_file() and artifact.stat().st_mtime >= report["started_at"]:
                shutil.copy2(artifact, dump / artifact.name)

    write(a.out / "results.json", report)
    print(f"engine ready smem={e.cfg.smem_bytes}", flush=True)
    for ctx in contexts:
        r = context_run(e, ctx, a)
        if "gpu_decode_us" in r:
            ac = cfg["accounting"]
            r["mbu"] = mbu(ac, ctx, r["gpu_decode_us"], ac["bandwidth_gbps"], batch)
            r["logical_bytes"] = useful_bytes(ac, ctx, batch)
        report["results"].append(r)
        write(a.out / "results.json", report)
        print(json.dumps({k: v for k, v in r.items() if k != "samples_us"}), flush=True)
        torch.cuda.empty_cache()
    report.update(
        finished_at=time.time(),
        all_fixed_contexts_pass=set(contexts) == set(cfg["contexts"])
        and all(r["numerical_pass"] for r in report["results"]),
    )
    write(a.out / "results.json", report)
    if not all(v["numerical_pass"] for v in report["results"]):
        raise SystemExit("Nonfinite logits")


if __name__ == "__main__":
    main()
