"""Regenerate or verify root SHA256SUMS.txt without altering frozen study files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SUMS_FILE = ROOT / "SHA256SUMS.txt"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_records():
    """Ensure none of the cryptographically frozen study files were modified."""
    ev = ROOT / "Repair-Final/evidence"
    locked = {}
    for name in ("freeze.json", "supplement.json", "test_done.json"):
        data = json.loads((ev / name).read_text(encoding="utf-8-sig"))
        for rel, digest in data.get("hashes", {}).items():
            if rel in locked and locked[rel] != digest:
                raise RuntimeError(f"Conflicting frozen digest for {rel}")
            locked[rel] = digest
    analyzed = json.loads((ev / "analyzed.json").read_text(encoding="utf-8-sig"))
    for fname, digest in analyzed["files"].items():
        locked[f"Repair-Final/results/{fname}"] = digest
    audit_test = json.loads((ev / "audit_test.json").read_text(encoding="utf-8-sig"))
    locked["Repair-Final/evidence/analyzed.json"] = audit_test["analyzed_sha"]
    test_open = json.loads((ev / "test_open.json").read_text(encoding="utf-8-sig"))
    if locked.get("Repair-Final/evidence/freeze.json") != test_open["freeze_sha256"]:
        raise RuntimeError("Conflicting frozen digest for Repair-Final/evidence/freeze.json")

    # The 500 per-block candidate archives are excluded from the Git snapshot.
    excluded = {
        f"Repair-Final/run/s{s}/b{b:02d}.npz"
        for s in range(10)
        for b in range(50)
    }
    checked = 0
    for rel, expected in sorted(locked.items()):
        if rel in excluded:
            continue
        target = (ROOT / rel).resolve()
        if not target.is_relative_to(ROOT) or not target.is_file():
            raise RuntimeError(f"Missing frozen study file: {rel}")
        actual = sha256(target)
        if actual != expected:
            raise RuntimeError(
                f"Frozen study file modified: {rel} (expected {expected}, got {actual})"
            )
        checked += 1
    return checked


def tracked_files():
    out = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files"], text=True, encoding="utf-8"
    )
    return sorted(
        line.strip()
        for line in out.splitlines()
        if line.strip() and line.strip() != "SHA256SUMS.txt"
    )


def render_sums(paths, newline="\n"):
    lines = []
    for rel in paths:
        target = (ROOT / rel).resolve()
        if not target.is_relative_to(ROOT) or not target.is_file():
            raise RuntimeError(f"Tracked file missing on disk: {rel}")
        lines.append(f"{sha256(target)}  {rel}")
    return newline.join(lines) + newline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify SHA256SUMS.txt matches tracked git files and frozen records without writing.",
    )
    args = parser.parse_args()

    frozen_count = verify_frozen_records()
    files = tracked_files()
    if not files:
        sys.exit("No tracked files found.")
    newline = "\r\n" if SUMS_FILE.is_file() and b"\r\n" in SUMS_FILE.read_bytes() else "\n"
    expected_text = render_sums(files, newline=newline)

    if args.check:
        if not SUMS_FILE.is_file():
            sys.exit("Missing SHA256SUMS.txt")
        actual_lines = SUMS_FILE.read_text(encoding="utf-8").splitlines()
        expected_lines = expected_text.splitlines()
        if actual_lines != expected_lines:
            actual_set = dict(line.split("  ", 1)[::-1] for line in actual_lines)
            expected_set = dict(line.split("  ", 1)[::-1] for line in expected_lines)
            missing = sorted(set(expected_set) - set(actual_set))
            extra = sorted(set(actual_set) - set(expected_set))
            changed = sorted(
                k
                for k in (set(expected_set) & set(actual_set))
                if actual_set[k] != expected_set[k]
            )
            details = []
            if missing:
                details.append(f"missing={missing[:5]} ({len(missing)} total)")
            if extra:
                details.append(f"extra={extra[:5]} ({len(extra)} total)")
            if changed:
                details.append(f"changed={changed[:5]} ({len(changed)} total)")
            sys.exit(
                "SHA256SUMS.txt is out of sync ("
                + "; ".join(details)
                + "). Run: python -B scripts/update_checksums.py"
            )
        print(
            f"OK: SHA256SUMS.txt matches {len(files)} tracked files "
            f"({frozen_count} frozen study digests intact)."
        )
        return

    SUMS_FILE.write_bytes(expected_text.encode("utf-8"))
    print(
        f"Updated SHA256SUMS.txt for {len(files)} tracked files "
        f"({frozen_count} frozen study digests intact)."
    )


if __name__ == "__main__":
    main()
