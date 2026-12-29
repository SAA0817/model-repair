"""Reconstruct the opening example, the six pairs in Figure 1 and run agreement.

Use the saved decisions and per-image scores. No fitting or new selection.
"""
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "Repair-Final"
RUN = ARCHIVE / "run"


def rows(name):
    with (ARCHIVE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def example():
    # Find the first accepted two-setting gradient edit without using test outcomes.
    dev = [r for r in rows("evidence/dev.csv")
           if r["seed"] == "0" and r["method"] == "sparse" and r["q"] == "2"]
    first = min((r for r in dev if int(r["selected"]) >= 0), key=lambda r: int(r["block"]))
    block = int(first["block"])
    assert (block, first["environments"], first["selected"]) == (22, "wall+window", "5")
    vocab = json.loads((ROOT / "configs/concepts.json").read_bytes())["concepts"]
    names = [vocab[int(x)] for x in first["columns"].split()]
    assert names == ["a book", "a puppy", "water", "a fence"]
    assert (first["feedback_initial_errors"], first["feedback_fixed"]) == ("4", "2")

    with np.load(RUN / "safe.npz") as data, np.load(RUN / "head0.npz") as head:
        mask = data["split"] == "dev"
        group, animal = data["e"][mask], data["y"][mask]
        before = head["concepts_logits"][mask].argmax(axis=-1) == animal
    with np.load(RUN / "selected.npz") as selected:
        method = selected["methods"].tolist().index("sparse")
        assert selected["winner"][0, block, method] == int(first["selected"])
        after = selected["dev_correct"][0, block, method].astype(bool)
    assert len(before) == len(after) == 182
    assert before.sum() == after.sum() == 168
    change = after.astype(int) - before.astype(int)
    assert (change == 1).sum() == (change == -1).sum() == 1
    cells = {}
    gains = []
    for setting in sorted(set(group)):
        for label, name in enumerate(["cat", "dog"]):
            cell = change[(group == setting) & (animal == label)]
            gains.append(cell.mean())
            if cell.any():
                cells[f"{setting} {name}"] = [int(cell.sum()), len(cell)]
    assert len(gains) == 8
    assert cells == {"window cat": [1, 18], "wall dog": [-1, 19]}
    gain = 100 * np.mean(gains)
    assert abs(gain - float(first["dev_macro_gain_pp"])) < 1e-12
    assert 0 < 100 / before.sum() <= 1
    return {"seed": 0, "block": block, "features": names,
            "net_correct_and_group_size": cells, "development_gain_pp": float(gain)}


def transfer(block):
    with np.load(RUN / "heldout.npz") as data:
        methods = data["methods"].tolist()
        env, labels = data["env"], data["y"]
        predictions = data["scores"].argmax(axis=-1)
        initial = data["ref"].argmax(axis=-1)
        selected = data["winner"]
    n_seeds, n_sets, n_methods, n_images = predictions.shape
    assert (n_seeds, n_sets, n_methods, n_images) == (10, 50, 8, 1422)
    assert np.all(initial == initial[0])
    mask = np.isin(env, ["bed", "car"])
    assert mask.sum() == 359
    same = np.all(predictions[..., mask] == predictions[0][..., mask], axis=(0, 3))
    assert same.sum() == 395

    m = methods.index("sparse")
    base = initial[:, 0] == labels
    edited = predictions[:, :, m] == labels
    change = edited.astype(int) - base[:, None].astype(int)
    assert np.all(change[selected[:, :, m] == -1] == 0)
    counts = {}
    effects = []
    for setting in ["bed", "car"]:
        here = change[..., env == setting]
        effects.append(100 * here.mean(axis=-1))
        counts[setting] = [int((here[0, block] == sign).sum()) for sign in [1, -1]]
        totals = (here[:, 20:, :] == 1).sum(axis=(1, 2)), (here[:, 20:, :] == -1).sum(axis=(1, 2))
        expected = (18, 15) if setting == "bed" else (7, 8)
        assert all(np.all(x == y) for x, y in zip(totals, expected))
    assert counts == {"bed": [2, 3], "car": [1, 1]}
    two = np.mean(effects, axis=0)[:, 20:]
    assert np.all((selected[:, 20:, m] == -1).sum(axis=1) == 23)
    assert np.all((two > 0).sum(axis=1) == 3)
    assert np.all((two < 0).sum(axis=1) == 4)

    # Pair each split set with the two corresponding single settings.
    settings = {int(r["block"]): r["environments"] for r in rows("evidence/dev.csv")
                if r["seed"] == "0" and r["method"] == "sparse"}
    assert len(settings) == 50
    for idx, name in settings.items():
        assert ("+" in name) == (idx >= 20)
    grouped = {}
    for name in sorted(set(settings.values())):
        idx = [i for i, x in settings.items() if x == name]
        assert len(idx) == 5
        grouped[name] = np.array([x[:, idx].mean() for x in effects])
    pairs = {}
    for r in rows("results/primary_by_pair.csv"):
        if r["contrast"] != "coverage":
            continue
        pair = r["pair"]
        a, b = pair.split("+")
        diff = grouped[pair] - (grouped[a] + grouped[b]) / 2
        np.testing.assert_allclose(diff, [float(r["bed_pp"]), float(r["car_pp"])], atol=1e-12, rtol=0)
        pairs[pair] = diff.tolist()
    assert len(pairs) == 6
    gap = np.mean(list(pairs.values()), axis=0)
    single = np.mean([v for k, v in grouped.items() if "+" not in k])
    assert np.allclose(gap.mean(), two.mean() - single, atol=1e-12, rtol=0)
    assert [round(x, 3) for x in (single, two.mean(), *gap, gap.mean())] == [
        -0.025, 0.018, 0.219, -0.133, 0.043]
    return {"example_fixes_and_new_errors": counts, "same_predictions_in_all_runs": int(same.sum()),
            "split_minus_single_pp_by_pair_bed_car": pairs, "split_minus_single_pp": float(gap.mean())}


def feedback():
    with np.load(RUN / "selected.npz") as data:
        ids = data["ids"]
    assert np.all(ids == ids[0]) and ids[0].size == 200
    _, times = np.unique(ids[0], return_counts=True)
    assert len(times) == 42 and times.max() == 15
    return {"distinct_photos": len(times), "max_uses": int(times.max())}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O to retain all checks.")
    case = example()
    print(json.dumps({"example": case, "transfer": transfer(case["block"]), "feedback": feedback()}, indent=2))
