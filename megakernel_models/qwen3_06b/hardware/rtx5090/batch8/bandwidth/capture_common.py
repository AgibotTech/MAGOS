import json
import statistics
from pathlib import Path

from agent.paths import ROOT, local_runtime

local_runtime()
import torch
from megakernel_models.metrics import batch_stats, reference_logits

ASSET = ROOT / "megakernel_models/qwen3_06b/hardware/rtx5090/batch8"
RUN = Path(__file__).resolve().parent


def capture(graph, logits, engine):
    expected = reference_logits(ASSET / "baselines")[128]
    assert logits.shape == expected.shape
    graph.replay()
    before = logits.detach().clone()
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    # Independent uninstrumented runs can use this same entry point.
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(31)]
    for begin, end in events:
        begin.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    timings = [start.elapsed_time(end) * 1000 for start, end in events]

    torch.cuda.cudart().cudaProfilerStart()
    graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()

    check = batch_stats(logits.detach().cpu(), expected)
    print(engine, "HF check", check["cosine"], check["max_abs"], flush=True)
    exact = torch.equal(before, logits)
    assert check["finite"] and exact
    print(json.dumps(dict(engine=engine, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                          torch=torch.__version__, hf_logits=check, replay_exact=exact,
                          cosine_pass=check["cosine"] >= 0.999, context=128, batch=8,
                          events_median_us=statistics.median(timings), events_us=timings)), flush=True)
