"""Reconstruct all development choices from cached predictions. Requires only NumPy."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "Repair-Final"
R = D / "run"
E = D / "evidence"

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def main():
    if not __debug__:
        raise RuntimeError("Run without -O so checks are enabled")
    frozen = load(E/"freeze.json")["hashes"]
    excluded = {f"Repair-Final/run/s{s}/b{b:02d}.npz" for s,b in np.ndindex(10,50)}
    assert len(frozen) == 557 and excluded <= set(frozen)
    for path, h in {**frozen, **load(E/"supplement.json")["hashes"]}.items():
        if path not in excluded:
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == h, path
    with np.load(R/"safe.npz") as data:
        dev = data["split"] == "dev"
        pool = data["split"] == "feedback_pool"
        y, e, ids = data["y"], data["e"], data["ids"]
    with np.load(R/"choices.npz") as data:
        correct, norm, fb, cols = (data[k] for k in ("correct","norms","feedback","columns"))
    with np.load(R/"selected.npz") as data:
        saved, selected, methods = data["winner"], data["dev_correct"], data["methods"].tolist()
        assert np.array_equal(ids[fb], data["ids"])
    assert correct.shape == (10,50,8,12,182) and not np.any(~np.isfinite(norm))
    assert np.array_equal(correct[:,:20,2], correct[:,:20,3])
    assert np.array_equal(norm[:,:20,2], norm[:,:20,3])
    with np.load(R/"heldout.npz") as data:
        assert np.array_equal(saved, data["winner"]) and data["methods"].tolist() == methods
    with (E/"dev.csv").open(encoding="utf-8") as fh:
        rows = {(int(t["seed"]),int(t["block"]),methods.index(t["method"])):t for t in csv.DictReader(fh)}
    assert len(rows) == 4000
    groups = [(e[dev] == name) & (y[dev] == k) for name in sorted(set(e[dev])) for k in (0,1)]
    assert len(groups) == 8 and min(map(np.count_nonzero, groups)) == 15
    ctx = ["wall","window","ground","table"]
    conditions = list(itertools.combinations(ctx,1)) + list(itertools.combinations(ctx,2))
    accepted = 0
    for s in range(10):
        with np.load(R/f"head{s}.npz") as h:
            base = [(h[k+"_logits"].argmax(1)==y) for k in ("concepts","visual")]
        for b in range(50):
            cond = conditions[b//5]
            rng = np.random.default_rng(20261115 + b%5)
            expected = []
            for name in cond:
                for k in (0,1):
                    eligible = np.where(pool & ~base[0] & (e==name) & (y==k))[0]
                    expected.extend(rng.choice(eligible, 2//len(cond), replace=False))
            assert expected == fb[s,b].tolist()
            for m in range(8):
                key = s,b,m
                old = base[int(methods[m]=="visual")][dev]
                assert np.all(correct[key][::4] == old)
                if m >= 5:
                    rnd = np.random.default_rng(2026121900+1000*(m-5)+10*(b//5)+b%5)
                    chosen = []
                    for _ in range(4):
                        chosen.append(int(rnd.choice([i for i in range(64) if i not in chosen])))
                    assert np.all(cols[key] == chosen)
                diff = correct[key].astype(np.int8) - old
                gains = np.stack([diff[:,g].mean(1) for g in groups],axis=1).mean(1)
                broken = (diff < 0).sum(1)
                valid = np.flatnonzero((gains > 0) & (100*broken <= old.sum()))
                win = min(valid, key=lambda j:(-gains[j],broken[j],norm[key][j],j),default=-1)
                row = rows[key]
                assert win == saved[key] == int(row["selected"]), key
                idx = max(win,0)
                assert np.array_equal(correct[key][idx], selected[key])
                assert np.isclose(100*gains[idx],float(row["dev_macro_gain_pp"]),rtol=0,atol=1e-13)
                assert broken[idx] == int(row["dev_broken"])
                assert len(valid) == int(row["feasible_options"])
                assert norm[key][idx] == float(row["delta_norm"])
                if win >= 0 and m in (2,3,5,6,7):
                    assert cols[key][idx//4].tolist() == list(map(int,row["columns"].split()))
                accepted += int(win>=0)
    print(f"OK: 500 feedback sets, 48,000 grid entries, 1,000 baseline entries, 4,000 choices ({accepted} retained).")
    print("Checked against the saved selections and the policy indices in heldout.npz.")

if __name__ == "__main__":
    main()
