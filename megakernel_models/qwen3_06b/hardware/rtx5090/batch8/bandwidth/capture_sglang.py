"""Insert a single capture at the published benchmark's graph replay site."""
from capture_common import ASSET, capture
from agent.paths import BUILD, ROOT
from megakernel_models import Asset
from megakernel_models.baselines.__main__ import command
from pathlib import Path
import sys
import tempfile

source = ROOT / "megakernel_models/baselines/rtx5090/sglang.py"
anchor = "                before = output.next_token_logits.clone()"
code = source.read_text()
assert code.count(anchor) == 1
code = code.replace(anchor, '                capture(graph, output.next_token_logits, "sglang")\n                return')
with tempfile.TemporaryDirectory(dir=BUILD / "runtime") as scratch:
    cmd, _ = command(Asset(ASSET), "sglang", Path(scratch) / "output", contexts=[128])
    sys.argv = [str(source), *cmd[3:]]
    exec(compile(code, str(source), "exec"), {"__name__": "__main__", "__file__": str(source),
         "__package__": "megakernel_models.baselines.rtx5090", "capture": capture})
