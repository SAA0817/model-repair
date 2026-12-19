"""Create an empty-output CPU replication workspace alongside the repository."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]

def inputs():
    evidence = ROOT / "Repair-Final/evidence"
    frozen = json.loads((evidence/"freeze.json").read_text())["hashes"]
    sup = json.loads((evidence/"supplement.json").read_text())["hashes"]
    records = {**frozen, **sup}
    for key, digest in sorted(records.items()):
        if key.startswith(("Repair-Final/evidence/", "Repair-Final/run/")):
            continue
        if key.startswith("Repair-Final/") and not key.startswith("Repair-Final/src/") and key not in (
            "Repair-Final/PLAN.md", "Repair-Final/DIAGNOSTICS.md"
        ):
            raise ValueError(key)
        src = (ROOT/key).resolve()
        if not src.is_relative_to(ROOT) or hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected input or changed file: {key}")
        yield key
    yield "repairlab/__init__.py"
    yield "scripts/export_choices.py"
    yield "scripts/check_choices.py"
    yield "Repair-Final/replay.py"

def prepare(dest):
    dest = Path(dest).resolve()
    if dest.is_relative_to(ROOT) or dest.exists():
        raise ValueError("Use a new destination outside the repository")
    files = list(inputs())
    dest.mkdir()
    for key in files:
        target = dest/key
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/key, target)
    for folder in ("run","evidence","qa"):
        (dest/"Repair-Final"/folder).mkdir()
    return len(files)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new directory outside this checkout")
    a=parser.parse_args()
    size=prepare(a.destination)
    print("Prepared",size,"files. No models were run. See docs/reproduction.md in the source checkout.")
