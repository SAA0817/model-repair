"""Compact the development evidence from an original run. No model inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Original project containing all 500 run/s*/b*.npz files")
    p.add_argument("output", type=Path, help="New .npz path")
    a = p.parse_args()
    if not __debug__ or a.output.exists():
        raise RuntimeError("Use a new output path and run without -O")
    run = a.source / "Repair-Final" / "run"
    freeze = json.loads((run.parent/"evidence/freeze.json").read_text(encoding="utf-8"))["hashes"]
    def archive(path):
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert sha == freeze[path.relative_to(a.source).as_posix()], path
        return np.load(path, allow_pickle=False)
    with archive(run/"safe.npz") as z:
        dev = z["split"] == "dev"
        assert dev.sum() == 182
        y = z["y"][dev]
    correct = np.zeros((10, 50, 8, 12, 182), dtype=bool)
    norms = np.zeros(correct.shape[:-1], dtype=np.float64)
    feedback = np.zeros((10, 50, 4), dtype=np.int32)
    cols = np.full((10, 50, 8, 3, 4), -1, dtype=np.int16)
    for s, b in np.ndindex(10, 50):
        with archive(run/f"s{s}"/f"b{b:02d}.npz") as z:
            logits = z["logits"][:, :, dev, :]
            correct[s,b] = logits.argmax(-1) == y
            norms[s,b] = z["norm"]
            feedback[s,b] = z["sel"]
            cols[s,b] = z["columns"]
    with a.output.open("xb") as out:
        np.savez_compressed(out, correct=correct, norms=norms, feedback=feedback, columns=cols)
    print("Verified 500 original block hashes and exported", a.output.stat().st_size, "bytes.")

if __name__ == "__main__":
    main()
