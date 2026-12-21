from capture_common import ASSET, capture, torch
from megakernel_models import Asset
from megakernel_models.baselines.rtx5090.megakernel import load_engine

target = Asset(ASSET)
engine = load_engine(ASSET, target.config)
fixture = target.inputs(128)
with torch.inference_mode():
    engine.prefill(fixture["prompts"])
    tokens = torch.tensor(fixture["tokens"], dtype=torch.long, device="cuda")

    def forward():
        engine.bufs.hidden.copy_(engine.embed[tokens])
        engine.run()

    forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    capture(graph, engine.bufs.logits, "megakernel")
