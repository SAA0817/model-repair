"""Verify or regenerate Model-Repair-Review summary tables without clobbering frozen files."""
import argparse
import csv
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
METHODS = [
    "concept_dense_bias_pooled",
    "concept_dense_fixed_bias_pooled",
    "concept_sparse_pooled",
    "concept_sparse_consistent",
    "visual_dense_bias_pooled",
]
NAMES = [
    "Dense concept, free bias",
    "Dense concept, fixed bias",
    "Sparse, pooled",
    "Sparse, worst context",
    "Dense visual, free bias",
]
SUMMARY_FIELDS = [
    "method",
    "q",
    "blocks",
    "repairs",
    "same_gain_pp",
    "rotation_gain_pp",
    "mixed_gain_pp",
    "same_break_pct",
    "rotation_break_pct",
    "mixed_break_pct",
]


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def compute_tables(analysis_dir):
    dev_rows = load_csv(analysis_dir / "development.csv")
    mixed_rows = load_csv(analysis_dir / "mixed_folds.csv")
    summary_rows = []
    table_lines = [
        "| Method | Edits q1 | Edits q2 | Gain q1 | Gain q2 | Break q1 | Break q2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    chart_lines = [
        "| Evaluation | q | Same | Rotation | Mixed | Rotation break (%) | Mixed break (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method, label in zip(METHODS, NAMES):
        per_q = []
        for q in ("1", "2"):
            sub_dev = [r for r in dev_rows if r["method"] == method and r["q"] == q]
            sub_mix = [r for r in mixed_rows if r["method"] == method and r["q"] == q]
            if not sub_dev or not sub_mix:
                raise ValueError(f"Missing rows for {method} q={q}")
            mean = lambda ds, key: statistics.mean(float(r[key]) for r in ds)
            repairs = sum(int(r["repair"]) for r in sub_dev)
            vals = [
                mean(sub_dev, "gain_pp"),
                mean(sub_dev, "rotated_gain_pp"),
                mean(sub_mix, "gain_pp"),
                mean(sub_dev, "break_pct"),
                mean(sub_dev, "rotated_break_pct"),
                mean(sub_mix, "break_pct"),
            ]
            summary_rows.append(
                {
                    "method": method,
                    "q": q,
                    "blocks": len(sub_dev),
                    "repairs": repairs,
                    "same_gain_pp": vals[0],
                    "rotation_gain_pp": vals[1],
                    "mixed_gain_pp": vals[2],
                    "same_break_pct": vals[3],
                    "rotation_break_pct": vals[4],
                    "mixed_break_pct": vals[5],
                }
            )
            per_q.append([f"{repairs}/{len(sub_dev)}", f"{vals[0]:.3f}", f"{vals[3]:.3f}"])
            chart_lines.append(
                "| "
                + " | ".join([label, q] + [f"{v:.3f}" for v in vals[:3] + vals[4:]])
                + " |"
            )
        table_lines.append(
            "| " + " | ".join([label] + [item for pair in zip(*per_q) for item in pair]) + " |"
        )
    return summary_rows, "\n".join(table_lines), "\n".join(chart_lines)


def verify_against_archived(analysis_dir, computed):
    archived = load_csv(analysis_dir / "summary.csv")
    if len(archived) != len(computed):
        raise ValueError(f"Row count mismatch: {len(computed)} vs {len(archived)}")
    for got, exp in zip(computed, archived):
        for key in ("method", "q"):
            if str(got[key]) != exp[key]:
                raise ValueError(f"Key mismatch for {key}: {got[key]} vs {exp[key]}")
        for key in ("blocks", "repairs"):
            if int(got[key]) != int(exp[key]):
                raise ValueError(f"Count mismatch for {key}: {got[key]} vs {exp[key]}")
        for key in SUMMARY_FIELDS[4:]:
            if abs(float(got[key]) - float(exp[key])) > 1e-12:
                raise ValueError(f"Numeric mismatch for {got['method']} {key}: {got[key]} vs {exp[key]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=HERE,
        help="Directory containing development.csv, mixed_folds.csv and summary.csv.",
    )
    parser.add_argument(
        "--manuscript",
        type=Path,
        help="Optional template containing [TABLE] and [CHART] placeholders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory to write generated summary.csv (and report.md if --manuscript is given).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify recomputed summary rows match the archived summary.csv without writing.",
    )
    parser.add_argument(
        "--allow-overwrite-frozen",
        action="store_true",
        help="Explicitly permit overwriting hash-locked Model-Repair-Review/analysis/summary.csv.",
    )
    args = parser.parse_args()

    analysis_dir = args.analysis_dir.resolve()
    computed, table_md, chart_md = compute_tables(analysis_dir)

    if args.check or (args.output_dir is None and args.manuscript is None):
        verify_against_archived(analysis_dir, computed)
        print(f"OK: verified {len(computed)} summary rows against {analysis_dir / 'summary.csv'}.")
        return

    if args.manuscript is not None and not args.manuscript.is_file():
        sys.exit(f"Manuscript template not found: {args.manuscript}")

    if args.output_dir is None:
        print(table_md)
        print()
        print(chart_md)
        return

    out_dir = args.output_dir.resolve()
    frozen_summary = (HERE / "summary.csv").resolve()
    if (out_dir / "summary.csv").resolve() == frozen_summary and not args.allow_overwrite_frozen:
        sys.exit(
            "Refusing to overwrite hash-locked Model-Repair-Review/analysis/summary.csv "
            "(locked in Repair-Final/evidence/supplement.json). Pass a different --output-dir "
            "or --allow-overwrite-frozen."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(computed)

    if args.manuscript is not None:
        rendered = (
            args.manuscript.read_text(encoding="utf-8")
            .replace("[TABLE]", table_md)
            .replace("[CHART]", chart_md)
        )
        (out_dir / "report.md").write_text(rendered, encoding="utf-8")
        print(f"Wrote summary.csv and report.md to {out_dir}")
    else:
        print(f"Wrote summary.csv to {out_dir}")


if __name__ == "__main__":
    main()
