# When Does Explanation-Guided Model Repair Generalize Across Environments?

**Junqi Mao · Honors Machine Learning · New York University · Fall 2026**

[Read the report](Repair-Final/output/pdf/Junqi_Mao_Model_Repair_Final.pdf) · [Editable Word copy](Repair-Final/output/docx/Junqi_Mao_Model_Repair_Final.docx) · [中文说明](Repair-Final/README.md) · [Reproduction guide](docs/reproduction.md)

A cat–dog classifier mislabels a dog photographed near a window. Given a fixed budget of four labeled mistakes, should all four come from window scenes or be split with a second context? This study tests how the resulting linear edits behave on two contexts excluded during repair: **bed** and **car**.

## Main findings

Under greedy sparse editing, spreading feedback across two contexts improved accuracy on bed images while lowering it on car images, leaving neither prespecified contrast with a reliable average advantage. Paired bootstrap intervals condition on the fitted models, feedback draws, and fixed target contexts.

| Prespecified comparison | Bed | Car | Equal-context mean | 97.5% paired image interval |
|---|---:|---:|---:|---:|
| Two feedback contexts minus corresponding singletons | +0.219 | −0.133 | +0.043 | [−0.141, +0.255] |
| Gradient selection minus three random schedules, two contexts | +0.006 | −0.101 | −0.047 | [−0.247, +0.134] |

All changes are in percentage points relative to each policy's own initial classifier. [Exact results](Repair-Final/results/primary.csv) · [By environment pair](Repair-Final/results/primary_by_pair.csv) · [Non-target damage and other controls](Repair-Final/results/methods.csv)

![Coverage and column selection. Both paired intervals cross zero.](Repair-Final/qa/primary.png)

The ten initializations produced different weights but identical primary estimates. Among the 30 two-context greedy decisions per seed, 23 kept the original head, three improved transfer and four reduced it. The same 42 feedback images are reused across 50 draws. [Post-hoc sensitivity checks](docs/sensitivity.md) examine how much individual images and draw labels matter.

## Reproduce the results on CPU

From the repository root, use Python 3.10 or 3.11 with NumPy. No network access, GPU, Git LFS or dataset download is needed after installing NumPy.

```sh
python -m pip install -r requirements.txt
python -B scripts/check_choices.py
python -B Repair-Final/replay.py
python -B scripts/sensitivity.py
```

The first check reconstructs all 4,000 development choices from a compact copy of the development predictions. The second independently recounts 32,000 group records, reproduces both 10,000-draw bootstrap series and compares 13 CSV files containing 33,232 data rows. It works in a temporary directory. The final command runs the exploratory diagnostics separately.

## Study design

- **Data.** 3,888 deduplicated MetaShift cat and dog images. The four repair contexts are wall, window, ground and table. Bed and car can appear during initial training and in the text vocabulary. They are excluded from feedback, reference data and development selection.
- **Models.** Frozen CLIP ViT-B/32 features with a 64-prompt concept head or a 512-dimensional visual head. The repair procedures update only the linear head.
- **Controls.** Dense updates, fixed and free bias, pooled and worst-context objectives, and matched random choices of four columns. Every method can retain its original classifier.
- **Evaluation.** The development rule requires a positive eight-cell mean gain and at most 1% of previously correct development predictions lost. A single locked evaluation covers 197 seen, 359 transfer and 866 non-target images. Damage on this evaluation never changes the chosen models.

## Repository map

| Location | Contents |
|---|---|
| [Analysis plan](Repair-Final/PLAN.md) and [diagnostics plan](Repair-Final/DIAGNOSTICS.md) | Internal decisions recorded before final testing, following earlier development |
| [Final experiment](Repair-Final/src) | Training, model selection, freeze, scoring, analysis and checks |
| [Classifier and repair code](repairlab) · [configs](configs) · [tests](tests) | Shared implementation, feature vocabulary and tests |
| [Evidence](Repair-Final/evidence) · [results](Repair-Final/results) · [diagnostics](Repair-Final/diagnostics) | Reproduction records, unrounded tables and sensitivity to the feedback sample |
| [Paper source](Repair-Final/paper) | Manuscript, references, PDF layout and Word builder |
| [Development analyses](Model-Repair-Review/analysis) · [pilot reports](reports) | Historical results from before the held-out evaluation |

The repository includes processed split metadata, cached features, small linear heads and saved scores. Original photographs, encoder weights, full intermediate candidate archives and local session records are excluded. See [data provenance](docs/reproduction.md#data-provenance) and the [earlier numerical portability check](docs/numerical-reproducibility.md).

I defined the overall project framework, guided the iterative experimental design, and made all final scientific decisions; AI tools assisted within that loop with drafting candidate plans, implementing and running code, analyzing results, generating figures, and editing prose (see Section 9.3 on page 8 of the report).
