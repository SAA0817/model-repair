"""Exploratory diagnostics requested after the primary analysis. No fitting or policy changes."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "Repair-Final"
R = D / "results"

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    original = json.loads((D/"evidence/analyzed.json").read_text(encoding="utf-8"))
    for file in ("image_contributions.csv", "bootstrap.npy", "primary.csv"):
        assert hashlib.sha256((R/file).read_bytes()).hexdigest() == original["files"][file]
    table = rows(R/"image_contributions.csv")
    boot = np.load(R/"bootstrap.npy", allow_pickle=False)
    for k, (key, drawkey) in enumerate([("coverage","coverage_sparse"),("columns","sparse_minus_random")]):
        samples = {}
        groups = {}
        rng = np.random.default_rng(2026121905)
        print("\nExploratory check:", key, "(percentage points)")
        for g, size in (("bed",183), ("car",176)):
            records = sorted((r for r in table if r["contrast"]==key and r["environment"]==g),
                             key=lambda r:int(r["test_index"]))
            assert len(records) == size
            a = np.array([float(t["mean_image_delta"])*100 for t in records])
            groups[g] = a
            indices = rng.integers(size,size=(10000,size))
            samples[g] = a[indices].mean(1)
            print(g, "mean", a.mean(), "nonzero", int((np.abs(a)>1e-10).sum()),
                  "97.5% interval", np.percentile(samples[g], [1.25,98.75]))
        np.testing.assert_allclose((samples["bed"]+samples["car"])/2, boot[k], atol=1e-12, rtol=0)
        point = (groups["bed"].mean()+groups["car"].mean())/2
        # Leave one image out, retaining the equal weighting of the two contexts.
        loo = np.concatenate([point+(a.mean()-a)/(2*(len(a)-1)) for a in groups.values()])
        print("leave one image out (range)", float(loo.min()), float(loo.max()))
        print("number of sign changes", int((loo*point<0).sum()))
        draws = np.array([float(t["mean_transfer_pp"]) for t in rows(D/"diagnostics/draw_sensitivity.csv")
                          if t["contrast"]==drawkey])
        assert len(draws)==5
        np.testing.assert_allclose(draws.mean(), point, atol=1e-12, rtol=0)
        print("leave one draw label out", (draws.sum()-draws)/4)
        diff = samples["bed"]-samples["car"]
        print("bed minus car", groups["bed"].mean()-groups["car"].mean())
        for level in (95,97.5):
            tail = (100-level)/2
            print("exploratory interval", level, np.percentile(diff,[tail,100-tail]))
if __name__ == "__main__":
    main()
