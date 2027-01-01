# Reproduction guide

The [revised report](report/) draws on the same experiment as the [course report](../Repair-Final/output/pdf/Junqi_Mao_Model_Repair_Final.pdf). These commands use saved predictions. They require no new training or inference.

## Offline checks

Use Python 3.10 or 3.11 and NumPy 1.24.2. Run from the repository root without Python's `-O` flag. File hashes refer to exact bytes, including line endings.

```sh
python -m pip install -r requirements.txt
python -B scripts/check_snapshot.py
python -B scripts/update_checksums.py --check
python -B scripts/check_report.py
python -B scripts/check_choices.py
python -B Repair-Final/replay.py
python -B Repair-Final/qa/check_inputs.py
python -B scripts/sensitivity.py
```

[The report checker](../scripts/check_report.py) first locates the earliest accepted two-setting edit in run 0 for the four-feature gradient rule. It finds block 22 in the [development log](../Repair-Final/evidence/dev.csv) before reading test outcomes. The group sizes in Section 1 come from the saved development split. For Table 1 it counts fixes and new errors on the bed and car photos. It also rebuilds the six comparisons in Figure 1 from the per-photo scores, checks agreement across the ten runs and counts the distinct feedback photos.

1. **Development.** The archive has 50 feedback sets per initialization, ten initializations, eight policy streams (five methods and three random schedules) and twelve scores per stream. The 48,000 entries plus 1,000 initial-head entries give 49,000 scores. The choice checker reconstructs feedback IDs, the three random column schedules, the eight-cell development objective, the damage rule and the tie order. It checks all 4,000 decisions against the exact policies sent to evaluation.
2. **Held-out results.** [The replay](../Repair-Final/replay.py) checks the recorded input and output hashes. A second counting implementation verifies all 32,000 group records, including overlapping subgroup summaries. It then regenerates the 13 tables, 33,232 data rows and 20,000 bootstrap values in temporary storage.
3. **Inputs and Figure 1 of the original report.** The metadata check verifies that source IDs stay together after deduplication, that the two transfer tags are absent from repair data, and that 60 historical means match the development tables. The earlier [cross-fitting script](../Model-Repair-Review/analysis/reproduce.py) documents the original calculation. It requires the old per-candidate files, which are excluded from this checkout. The stored per-draw and per-partition tables support the figure check directly.
4. **Exploration.** [Sensitivity](sensitivity.md) reuses the archived results. Its leave-one-out estimates and separate target comparisons were added after the primary analysis.

### Files and verification boundaries

- [Freeze record](../Repair-Final/evidence/freeze.json) contains the original 557 hashes. The checkout includes 57 of those files verbatim. The other 500 are detailed `run/s*/b*.npz` candidate archives, about 1 GB in total. Their original names and digests remain in the record. The archive is an internal time-stamped record following pilot results, without public preregistration.
- [Choice export](../scripts/export_choices.py) verified all 500 block hashes locally before exporting `Repair-Final/run/choices.npz`. It stores development correctness flags, norms, feedback row indices and column IDs. The export was produced after the main study. It supports decision checks, but a fresh clone cannot independently reconstruct every original candidate logit without refitting.
- `Repair-Final/run/heldout.npz` contains 1,422 image IDs, labels, environments, splits, baseline logits, selected logits and policy indices. Replaying it does not generate new observations. Saved weights for the small linear heads and retained edits are also included.
- [Historical numerical check (ZH)](numerical-reproducibility.md) documents 780 seed-0 candidates outside the original cross-backend tolerance with no class-label changes. The original failed check remains recorded. In the archived command log the absolute Python executable path was replaced with `python`.
- [Package checksums](../SHA256SUMS.txt) cover the files included in this Git snapshot. They are separate from the original experiment freeze.

### Frozen study boundary and `.gitattributes`

- **89 experimental files are immutable:** `Repair-Final/PLAN.md`, `Repair-Final/DIAGNOSTICS.md`, `Repair-Final/src/*`, `Repair-Final/run/*`, `Repair-Final/results/*`, `Repair-Final/evidence/*`, plus the locked inputs, configs, scripts and historical reports recorded in `Repair-Final/evidence/{freeze,supplement,test_done,analyzed}.json` (including [the historical pilot report (ZH)](../reports/2026-11-17-full-experimental-report.md) and [the development protocol (ZH)](experimental-protocol-v2.md)). Do not modify these files in place; keep any new work in a separate replication directory or outside the frozen paths.
- **Line-ending preservation:** `.gitattributes` sets `* -text` so Git checks out the exact stored bytes (LF/CRLF) on Windows, Linux and macOS, ensuring SHA-256 verification succeeds identically across platforms.
- **Snapshot checksum updates:** After editing non-frozen documentation or helper tooling, run `python -B scripts/update_checksums.py` to refresh root `SHA256SUMS.txt` (it verifies all frozen study digests first and refuses to proceed if any frozen file changed). Use `python -B scripts/update_checksums.py --check` to verify no drift.

## Optional research environment

The original machine used Windows, Python 3.10.10, NumPy 1.24.2 and PyTorch 2.0.0+cu117 with four CPU threads for repair. The research requirements include optional image acquisition and plotting libraries. Node.js is used by the offline annotation-interface tests. Run the tests from the checkout root.

```sh
python -m pip install -r requirements-research.txt
python -B -m unittest discover -s tests
```

### Independent replication

Prepare a separate directory with the recorded input files and no run outputs. This command only creates files. It refuses an existing destination and does not copy the original held-out scores.

```sh
python -B scripts/prepare_replication.py ../repair-replication
```

For a **new** CPU run, change to the newly created directory. The original run took about 27 minutes for the candidate fits. Allow at least 2 GiB of free space. The examples below stop on the first error.

**PowerShell (Windows):**

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
foreach ($step in 'heads','fit','synthetic','diagnose','sealaux','verify') {
  python -B "Repair-Final/src/$step.py"
  if ($LASTEXITCODE -ne 0) { throw "Stopped at $step" }
}
python -B Repair-Final/src/score.py freeze
if ($LASTEXITCODE -ne 0) { throw 'Freeze failed' }
```

**Bash (Linux / macOS):**

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export PYTHONUTF8=1
for step in heads fit synthetic diagnose sealaux verify; do
  python -B "Repair-Final/src/${step}.py"
done
python -B Repair-Final/src/score.py freeze
```

Inspect the new verification record before a one-time evaluation. The pipeline intentionally checks the historical choice IDs and the training backend. If a check fails, record the discrepancy before scoring. Keep the test marker intact.

**PowerShell (Windows):**

```powershell
python -B Repair-Final/src/score.py evaluate
if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
foreach ($step in 'analysis','audit_test','secondary') {
  python -B "Repair-Final/src/$step.py"
  if ($LASTEXITCODE -ne 0) { throw "Stopped at $step" }
}
python -B Repair-Final/replay.py
```

**Bash (Linux / macOS):**

```bash
set -euo pipefail
python -B Repair-Final/src/score.py evaluate
for step in analysis audit_test secondary; do
  python -B "Repair-Final/src/${step}.py"
done
python -B Repair-Final/replay.py
```

An independent replication uses the same test images and cannot supply a fresh confirmation of the findings. The original data, selection rules, training recipe and [limitations](../Repair-Final/PLAN.md) still apply.

## Data provenance

The split uses [MetaShift](https://github.com/Weixin-Liang/MetaShift) contextual subsets and images obtained through the GQA/Visual Genome sources in [the downloader](../scripts/download_metashift.py). [The split manifest](../data/processed/metashift/manifest.json) contains image IDs, hashes, tags, relative paths and split assignments. [The feature builder](../scripts/cache_features.py) uses OpenAI CLIP ViT-B/32 via [OpenCLIP](https://github.com/mlfoundations/open_clip). [Cache provenance](../artifacts/features/provenance.json) identifies the checkpoint and feature inputs. No raw photographs or encoder checkpoints are included.

## Paper files

Read the revised edition [online](report/), as a [PDF](report/Junqi_Mao_Model_Repair_Revised.pdf) or in [Word](report/Junqi_Mao_Model_Repair_Revised.docx). The new figure uses the six coverage rows of [the pairwise results](../Repair-Final/results/primary_by_pair.csv).

The original [PDF](../Repair-Final/output/pdf/Junqi_Mao_Model_Repair_Final.pdf) and [DOCX](../Repair-Final/output/docx/Junqi_Mao_Model_Repair_Final.docx) are ready to read. [Manuscript text](../Repair-Final/paper/report.md) uses explicit page and figure markers. For local drafting, run `python -B Repair-Final/paper/layout.py --preview` on Windows with Georgia and Arial installed. The Word builder uses the final PDF, its saved layout coordinates and Poppler's `pdftoppm`. Keep edits in a separate copy to preserve the original evidence.
