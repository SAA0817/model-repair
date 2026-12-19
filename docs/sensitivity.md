# How sensitive is the main result?

This check was added **after** the report and the held-out evaluation. The two primary comparisons, their intervals and all model choices remain unchanged. The calculations use the [stored per-image contributions](../Repair-Final/results/image_contributions.csv) and [draw summaries](../Repair-Final/diagnostics/draw_sensitivity.csv).

## A small mean can change sign

Spreading four feedback examples across two contexts changed equal-weight transfer by **+0.0430 percentage points** for the pooled greedy policy. Only 25 of 359 transfer images had a nonzero average contribution, 15 in bed and 10 in car.

- Leaving out one image at a time while retaining equal context weights gives a range of −0.0022 to +0.0712 pp. One omission reverses the sign.
- Leaving out one draw label across all conditions gives a range of −0.0303 to +0.1057 pp. One omission reverses the sign.
- Each of the ten initializations yields the same primary contrast. Reinitialization alone supplies little information about the effect of changing the training sample.

## Context differences

| Coverage effect | Estimate (pp) | Exploratory 97.5% paired image interval (pp) |
|---|---:|---:|
| Bed | +0.219 | [−0.082, +0.592] |
| Car | −0.133 | [−0.360, +0.047] |
| Bed minus car | +0.351 | [−0.011, +0.774] |

For bed minus car, the 95% interval is [+0.031, +0.723] pp. These are post-hoc intervals at two nominal levels. They condition on the same two environments, training realizations and feedback draws. They provide a reason to investigate context differences on new data and do not establish a general interaction.

## Calculation

For image i with average correctness contrast dᵢ in percentage points, environment mean μ and environment size n, its removal shifts the overall estimate by (μ − dᵢ) / [2(n − 1)]. A draw label indexes the same sampling run across conditions, which can select different images. Removing it drops the corresponding runs together.

Run `python -B scripts/sensitivity.py` from the repository root. It uses the original paired resampling stream and first checks agreement with both archived bootstrap series. It never evaluates the classifier.
