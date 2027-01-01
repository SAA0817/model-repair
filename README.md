# Which four mistakes should we correct?

[![Verify](https://img.shields.io/github/actions/workflow/status/SAA0817/model-repair/verify.yml?branch=main&style=flat&label=verify)](https://github.com/SAA0817/model-repair/actions/workflows/verify.yml)
[![License: MIT / CC BY 4.0](https://img.shields.io/badge/license-MIT%20%2F%20CC--BY--4.0-blue?style=flat)](LICENSE)
[![Python 3.10 | 3.11](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue?style=flat)](requirements.txt)

Junqi Mao · NYU Honors Machine Learning · Fall 2026

**[Read the revised report](docs/report/)** · [PDF](docs/report/Junqi_Mao_Model_Repair_Revised.pdf) · [Word](docs/report/Junqi_Mao_Model_Repair_Revised.docx) · [Related papers](docs/related-work.md) · [Reproduce the results](docs/reproduction.md)

A cat–dog classifier gets four photos wrong. If we can give it the correct labels, should we take all four mistakes from one setting or split them across two?

In one trial, I used two photos tagged “wall” and two tagged “window.” The repair fixed two of those mistakes. On 182 separate photos it got one more cat right and one more dog wrong. The total stayed at **168 correct**. Why did the rule accept the repair?

I gave each animal and setting the same weight. The gain was one cat out of 18. The loss was one dog out of 19. That tiny difference was enough. On the bed and car test photos, the same edit fixed three errors and introduced four.

## What happened across all six pairs of settings?

I used four settings for repairs on MetaShift photos. Each pair combines two of wall, window, ground and table. I compared splitting four corrections across the pair with using all four from either setting, averaging the two alternatives. Bed and car appeared in initial training. I excluded them throughout repair, including the choice of which edit to keep.

![Splitting the corrections helped on five of six pairs for bed photos and hurt on five for car photos. The other comparisons tied.](docs/report/transfer.png)

The advantage on bed photos largely canceled the loss on car photos. The table gives changes in **percentage points**. The mean gives bed and car equal weight. The two planned comparisons have 97.5% intervals from resampling photos within each setting.

| Comparison | Bed | Car | Mean | Interval for mean |
|---|---:|---:|---:|---:|
| One setting vs. original | −0.164 | +0.114 | −0.025 | — |
| Two settings vs. original | +0.055 | −0.019 | +0.018 | — |
| Two settings vs. one | +0.219 | −0.133 | +0.043 | [−0.141, +0.255] |
| Gradient vs. random feature selection | +0.006 | −0.101 | −0.047 | [−0.247, +0.134] |

**Neither planned comparison gave a clear winner.** In each training run, the four-feature gradient rule kept the original classifier in 23 of 30 trials with two settings. Three edits helped on average across bed and car, and four hurt. Ten initializations gave the same counts. Only 42 distinct photos supplied the 200 feedback slots.

[Primary results](Repair-Final/results/primary.csv) · [By pair](Repair-Final/results/primary_by_pair.csv) · [All methods](Repair-Final/results/methods.csv) · [How much can one photo matter?](docs/sensitivity.md)

## Check the numbers on a CPU

Use Python 3.10 or 3.11 from the repository root. The saved scores let you check the results without fitting a model.

```sh
python -m pip install -r requirements.txt
python -B scripts/check_report.py
python -B scripts/check_choices.py
python -B Repair-Final/replay.py
python -B scripts/sensitivity.py
```

The first script traces the opening example and rebuilds the six comparisons in the figure. The next two check all 4,000 choices and reproduce 13 result tables and both sets of 10,000 bootstrap estimates. The last script examines how the answer depends on individual images. See the [full guide](docs/reproduction.md) for checksums and training instructions.

## Repository map

| Location | Contents |
|---|---|
| [Analysis plan](Repair-Final/PLAN.md) and [diagnostics plan](Repair-Final/DIAGNOSTICS.md) | Internal decisions recorded before final testing, following earlier development |
| [Final experiment](Repair-Final/src) | Training, model selection, freeze, scoring, analysis and checks |
| [Classifier and repair code](repairlab) · [configs](configs) · [tests](tests) | Shared implementation, feature vocabulary and tests |
| [Evidence](Repair-Final/evidence) · [results](Repair-Final/results) · [diagnostics](Repair-Final/diagnostics) | Reproduction records, unrounded tables and sensitivity to the feedback sample |
| [Original paper source](Repair-Final/paper) | Original text, references and build scripts |
| [Development analyses](Model-Repair-Review/analysis) · [pilot reports](reports) | Historical results from before the held-out evaluation |

The archive includes the split assignments, saved CLIP features, fitted classifiers and predictions. See [data sources](docs/reproduction.md#data-provenance) for the original images and encoder.

> **Frozen study boundary:** 89 experimental files—`Repair-Final/{PLAN.md,DIAGNOSTICS.md,src,run,results,evidence}`, core configs/inputs, and locked historical records listed in `Repair-Final/evidence/{freeze,supplement,test_done,analyzed}.json`—are cryptographically immutable so offline replay remains exact. `.gitattributes` sets `* -text` to preserve exact file bytes across operating systems. After editing non-frozen docs or tooling, refresh root `SHA256SUMS.txt` with `python -B scripts/update_checksums.py`.

## Earlier version, license and citation

[Original course PDF](Repair-Final/output/pdf/Junqi_Mao_Model_Repair_Final.pdf) · [Original Word file](Repair-Final/output/docx/Junqi_Mao_Model_Repair_Final.docx) · [原版中文说明 (ZH)](Repair-Final/README.md)

I chose the questions and made the final experimental decisions. AI tools assisted with the research, code, analysis, figures and writing, including this revision. The original experiment and course report are unchanged.

- **License:** Source code is licensed under the [MIT License](LICENSE). Research reports, figures, documentation and derived experimental result archives are licensed under [CC BY 4.0](docs/report/LICENSE).
- **Citation:** See [CITATION.cff](CITATION.cff) or use:

```bibtex
@misc{mao2026modelrepair,
  author       = {Junqi Mao},
  title        = {Which Four Mistakes Should We Correct? Explanation-Guided Model Repair Across MetaShift Environments},
  year         = {2026},
  howpublished = {\url{https://github.com/SAA0817/model-repair}},
  note         = {NYU CSCI-GA 3033 Honors Machine Learning}
}
```
