"""Keep one work-log row per proposal and archive candidate code every five proposals."""
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

PROPOSAL_TYPES = ("graph", "operator", "schedule")


def _now():
    return datetime.now(timezone.utc).isoformat()


def record_trial(directory, event, **fields):
    """Append a search observation to the run details."""
    row = dict(time=_now(), event=event, **fields)
    with (Path(directory) / "trials.jsonl").open("a") as out:
        out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _snapshot_member(member):
    path = Path(member.name)
    if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
        return None
    member.uid = member.gid = 0
    member.uname = member.gname = ""
    return member


def record_proposal(searchwork, proposal):
    """Merge fields by ID and snapshot populated candidate code every fifth new ID."""
    if not isinstance(proposal, dict) or not isinstance(proposal.get("id"), str) or not proposal["id"].strip():
        raise ValueError("a proposal requires a nonempty id")
    if {"number", "time", "snapshot"}.intersection(proposal):
        raise ValueError("number, time and snapshot are assigned by the work log")
    if proposal.get("type") == "DAG":
        proposal = dict(proposal, type="graph")
    root = Path(searchwork)
    root.mkdir(parents=True, exist_ok=True)
    code = root / "code"
    path = root / "log.jsonl"

    with (root / ".log.lock").open("a") as lock, TemporaryDirectory(dir=root) as staging_dir:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        temp = Path(staging_dir)
        # Retain mixed legacy event streams verbatim before updating the proposal log.
        proposals = [r for r in rows if r.get("type") in (*PROPOSAL_TYPES, "DAG") and r.get("id") and r.get("idea")]
        row = next((r for r in proposals if r["id"] == proposal["id"]), None)
        if row is None:
            if proposal.get("type") not in PROPOSAL_TYPES:
                raise ValueError("new IDs require type graph, operator or schedule")
        elif "type" in proposal:
            if proposal["type"] != ("graph" if row["type"] == "DAG" else row["type"]):
                raise ValueError("an existing proposal must keep its type")
            proposal = dict(proposal, type=row["type"])
        idea = proposal.get("idea", row and row["idea"])
        if not isinstance(idea, str) or not idea.strip():
            raise ValueError("a proposal requires a nonempty idea")
        if len(proposals) != len(rows):
            history = root / "runs" / f"legacy-{path.stat().st_mtime_ns}.jsonl"
            history.parent.mkdir(exist_ok=True)
            (temp / "history").write_bytes(path.read_bytes())
            (temp / "history").replace(history)
        if row is None:
            row = dict(number=len(proposals) + 1, time=_now())
            if row["number"] % 5 == 0 and any(p.is_file() for p in code.rglob("*")):
                row["snapshot"] = f"snapshots/{row['number']:05d}.tar.gz"
                with tarfile.open(temp / "snapshot", "w:gz", dereference=True) as archive:
                    archive.add(code, arcname="code", filter=_snapshot_member)
            proposals.append(row)
        row.update(proposal)
        (temp / "log").write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in proposals))
        if (temp / "snapshot").exists():
            destination = root / row["snapshot"]
            destination.parent.mkdir(exist_ok=True)
            (temp / "snapshot").replace(destination)
        (temp / "log").replace(path)
    return row


def arguments(parser):
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--asset", type=Path, help="use the asset's searchwork directory")
    dest.add_argument("--searchwork", type=Path, help="explicit experiment directory")
    parser.add_argument("--proposal", type=Path, help="JSON object for additional fields such as measurements")
    parser.add_argument("--id", help="reuse this ID to update an existing experiment")
    parser.add_argument("--type", choices=PROPOSAL_TYPES, help="required for a new ID")
    parser.add_argument("--idea", help="required for a new ID")
    parser.add_argument("--parent")
    parser.add_argument("--status")
    parser.add_argument("--note", dest="interpretation", help="result or reason for stopping")


def run(args):
    proposal = json.loads(args.proposal.read_text()) if args.proposal else {}
    if not isinstance(proposal, dict):
        raise ValueError("expected a JSON object")
    if args.id and "id" in proposal and args.id != proposal["id"]:
        raise ValueError("--id differs from the proposal ID")
    for key in ("id", "type", "idea", "parent", "status", "interpretation"):
        if (value := getattr(args, key)) is not None:
            proposal[key] = value
    root = args.searchwork or args.asset / "searchwork"
    print(json.dumps(record_proposal(root, proposal), ensure_ascii=False))
