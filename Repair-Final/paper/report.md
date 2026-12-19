# When Does Explanation-Guided Model Repair Generalize Across Environments?

@by Junqi Mao   /   New York University   /   CSCI-GA 3033 Honors Machine Learning   /   Fall 2026

## Abstract

When repairing a classifier with four labeled mistakes, does splitting feedback across two contexts transfer better to unseen contexts than using one? I test four-feature edits to a CLIP cat–dog classifier on MetaShift across 50 feedback sets and ten initializations. On held-out contexts excluded during repair, broader feedback changed accuracy by +0.219 percentage points (pp) on bed and −0.133 pp on car, yielding an equal-context transfer difference of +0.043 pp (97.5% paired image interval [−0.141, +0.255]). Under two-context feedback, gradient feature selection differed from random selection by −0.047 pp [−0.247, +0.134]. Neither contrast establishes a reliable average gain, yet across all six feedback pairs broader coverage never hurt bed and never helped car. Estimates varied across feedback draws while remaining identical across initializations.

## 1   Introduction

Suppose a cat–dog classifier mistakes a dog near a window for a cat. Given four labeled corrections, should they all come from window scenes or be split with a second context? Ideally, an edit should also help on contexts excluded during repair, such as dogs in cars, without breaking existing predictions, making repair a generalization problem rather than a purely local fix.

My proposal predicted that broader feedback would favor transferable edits. At a fixed four-error budget, I ask whether two-context feedback improves transfer to excluded contexts over one context, whether editing four named concept features outperforms dense last-layer retraining, and whether optimizing the worst-off feedback context limits collateral damage. I also add a matched random-column control to isolate the contribution of gradient-based feature choice.

## 2   Background

Concept bottleneck models expose intermediate attributes for inspection and intervention [1], and post-hoc variants apply this idea to frozen pretrained encoders [2]. I edit global classifier weights over a fixed bank of text similarities, ranking candidate columns by gradient magnitude—a simpler analogue to attribution-guided editing such as COAR [3] that allows a matched random control.

Because last-layer retraining alone can improve group robustness [4], I include dense updates in the same feature space. Group DRO [5] motivates protecting the worst subgroup, adapted here by minimizing the largest loss increase across observed feedback contexts relative to their initial losses. Since subpopulation shifts behave unevenly across metrics [6], I report transfer alongside non-target regressions and worst-cell accuracy.

---
## 3   Data and feedback

### 3.1   Split construction and unseen environments

MetaShift groups real photographs by contextual visual tags [7]. I built a cat–dog subset by removing dual-label IDs and merging seven reviewed near-duplicate pairs, leaving 3,888 images. Each image received one primary context, prioritizing bed and car ahead of the four repair contexts (wall, window, ground, table) and favoring rarer tags within each tier. Full tag lists, including merged tags, confirmed that no bed- or car-tagged image entered the feedback, reference, or development splits.

@title Table 1. Dataset splits and context exclusions.

[DATA]

@cap Each image belongs to one split. The four repair contexts are wall, window, ground, and table; “Other” denotes images assigned to none of the six named contexts.

Although bed and car are excluded during repair, initial training includes 120 bed images and 117 car images, and both words appear in the concept bank, so transfer here can reuse signal already present in the base classifier.

### 3.2   Feedback budget and error sampling

The proposal specified 16, 32, or 64 errors, but the concept head made only 47 mistakes among 551 screened images, leaving just one of 33 budget–context combinations feasible. In that 16-error, four-context pilot, none of 54 candidates satisfied both development criteria; before final testing I cut the budget to four and added smaller edit scales, which the pilot does not separate.

Single-context draws (q = 1) use two cats and two dogs, while two-context draws (q = 2) take one of each per context. Because ground has only two misclassified dogs, five draws (without replacement within each draw) across four singletons and six pairs produce 50 sets reusing 42 images across 200 slots (one image appears 15 times).

All methods see identical IDs within each draw. The visual head errs on 163 of 200 slots, and the mistaken concept head averages 67.5% confidence on singletons and 66.5% on pairs. Class balance is exact, though image identity and confidence vary, and finding four errors still requires screening the full pool.

---
## 4   Models, updates, and selection

### 4.1   Base classifiers

Frozen CLIP ViT-B/32 [8] yields a normalized 512-dimensional image vector. I train linear softmax heads on either this vector or its cosine similarities to 64 prompts (such as “a photo of a cat.”) covering classes, attributes, and contexts, standardizing on training data alone and fitting with 500 full-batch Adam steps (learning rate 0.02, weight decay 0.01).

With regularization fixed, ten initializations (seeds 0–9) satisfied all feedback conditions and produced identical predictions on all 2,466 non-test images within each head family. The concept head scored 1,474/1,551 on train and 168/182 on development, versus 1,548 and 163 for the visual head.

### 4.2   Repair objectives and feature selection

Let d(e) denote edited minus initial mean cross-entropy on feedback from context e. Given weight update U and bias update v, each repair minimizes

[LOSS]

@cap T takes the mean or maximum of d(e); KL averages divergence from initial to edited class distributions on the reference set, and squared norms penalize parameter movement (with v = 0 under fixed bias).

Dense baselines update all columns simultaneously (free or fixed bias on concepts; free bias on visual features). Sparse methods freeze the bias and run four greedy rounds, activating the remaining column with largest gradient norm, resetting Adam, and updating active columns for 40 steps. Both objectives coincide when q = 1.

Three random controls draw four distinct columns sequentially under the same pooled sparse optimizer, shared across seeds and penalties, selected independently, and averaged. Every fit runs 160 Adam steps (learning rate 0.02), with sparse methods adding four selection gradients.

### 4.3   Development selection rule

Across reference weights (0.1, 1, 10) and step scales (0, 0.25, 0.5, 1), an update qualifies if it achieves positive macro-averaged gain over the eight context–class cells while losing at most 1% of initially correct development predictions (at most one image for either head). Ties favor higher gain, fewer losses, smaller update norm, and grid order; otherwise the initial head is kept, and all primary averages include these no-edit trials.

@key Macro-averaged selection can accept an edit with zero net gain

The first accepted two-context greedy edit (seed 0, wall and window, draw 3) chose book, puppy, water, and fence. It fixed a window cat (of 18) while breaking a wall dog (of 19), yielding 100 × (1/18 − 1/19) / 8 = 0.037 pp at a 1/168 (0.60%) break rate despite zero net change in total correct count.

---
## 5   Development-set optimism and held-out audit

Selecting and evaluating an edit on the same set inflates apparent gains [9]. Here the rule forces nonnegative development gain, and uneven cell sizes magnify single flips: one correction adds 0.83 pp in the smallest cell versus 0.30 pp in the largest, while the 1% cap turns on one example.

### 5.1   Cross-validated development check (seed 0)

I held out each of the four development contexts in turn, selected on the other three, and combined held-out predictions to compute eight-cell gain, repeating the same split over 100 random partitions of matching fold sizes (57, 40, 48, 37) with fixed candidate fits.

@title Figure 1. Mean development gain across selection procedures (pp).

[HISTORY]

@cap Each mark averages 20 (q = 1) or 30 (q = 2) feedback sets; mixed folds also average 100 partitions. All three protocols use the same 182 development images with the reference set fixed.

All four concept methods turned negative on average under both splits at both coverage levels. At q = 2, pooled sparse gain fell from +0.301 pp on the selection set to −0.165 pp under context rotation and −0.275 pp on mixed folds, while the visual head retained +0.125 pp under rotation at a 1.104% break rate.

### 5.2   Implications for final evaluation

Because performance also declined on mixed folds, smaller selection splits and shifting group composition prevent cleanly attributing the drop to context shift, especially since feedback and reference images still include all four contexts. These folds diagnose development-set reuse and motivate evaluating one locked choice per trial on separate test images.

Seed-0 diagnostics were already known when designing this extension; I recorded both primary contrasts before running the new fits and locked all selected models and scoring code prior to a single held-out evaluation.

---
## 6   Held-out transfer results

### 6.1   Prespecified primary contrasts

Each policy is measured by accuracy change from its own initial head, with transfer gain averaging bed and car equally.

Contrast A measures coverage for pooled greedy editing by subtracting the mean gain of each pair’s two singletons from its two-context gain. Contrast B subtracts the mean of the three random schedules from pooled greedy on the same two-context feedback, weighting all six pairs, five draws, and ten seeds equally.

@title Figure 2. Paired transfer-gain contrasts with 97.5% intervals (pp).

[PRIMARY]

@cap Squares show equal-weighted bed–car means with paired 97.5% intervals; A tests coverage and B tests column choice.

Broadening feedback improved bed accuracy (+0.219 pp) while hurting car (−0.133 pp), averaging +0.043 pp [−0.141, +0.255]. Across all six pairs, bed never declined and car never improved. Gradient selection differed from random selection by −0.047 pp [−0.247, +0.134], driven largely by car; because both intervals cross zero, neither establishes a reliable average advantage or equivalence.

@title Table 2. Paired transfer contrasts by feedback pair (pp).

[PAIRS]

@cap Values are in pp. Because each singleton enters three pairs over fixed target images, rows are correlated comparisons.

Intervals average paired correctness differences per image and resample images separately within bed and car across 10,000 shared draws. The 1.25th and 98.75th percentiles give Bonferroni-adjusted 97.5% intervals, conditional on these fitted models, draws, and target contexts.

---
## 7   Transfer, regressions, and baseline comparisons

Initially, the concept head correctly classified 183/197 seen, 166/183 bed, 160/176 car, and 815/866 non-target (“Other”) images, compared with 179, 164, 161, and 812 for the visual head. Car–cat was the weakest transfer cell for both (40/53 and 46/53), alongside 108 bed cats, 75 bed dogs, and 123 car dogs.

@title Table 3. Transfer accuracy, collateral damage, and worst-cell change by policy.

[METHODS]

@cap Edits = retained updates / trials; Greedy and Worst are pooled and worst-context sparse edits; Dense uses concept inputs; Random averages three schedules. Break is the percentage of initially correct Other images broken; gains are in pp. Dev weights eight cells equally; Min averages change in the lowest transfer cell.

### 7.1   Sparse concept edits versus dense retraining

At q = 2, greedy sparse editing gained +0.018 pp—nearly matching fixed-bias dense concept updates (+0.017 pp) and trailing free-bias dense updates (+0.075 pp)—while breaking fewer non-target predictions than either. Visual-head updates gained +0.079 pp from a different starting set at a 0.460% average break rate, leaving sparse editing with no clear edge at comparable damage.

### 7.2   Worst-context objective and individual edit behavior

Optimizing the worst feedback loss change raised two-context transfer from +0.018 to +0.045 pp and lowered non-target break from 0.078% to 0.063%, helping car at the expense of bed while weakest-cell accuracy still dipped slightly; differing edit rates make this comparison descriptive.

Across 300 two-context greedy trials (reusing the 866 Other images), edits fixed 380 wrong predictions while breaking 190 of 244,500 initially correct ones. On the transfer split, the Section 4.3 example fixed two bed images and one car image while breaking three on bed and one on car.

---
## 8   Sources of variance and effective sample size

### 8.1   Sensitivity to initialization and feedback draws

Although the ten seeds converged to distinct weights, they gave identical test predictions before repair. Across 400 method–feedback combinations (counting random schedules separately), 399 kept the exact same grid choice and 395 gave identical transfer predictions, leaving both primary contrasts invariant across seeds and adding little independent evidence.

@title Table 4. Range of transfer contrasts across seeds, draws, and feedback pairs (pp).

[SENSITIVITY]

@cap Each range fixes one index and averages over the other two; draw labels index distinct image draws across conditions. Lower rows compare two-context gains descriptively in pp.

By contrast, coverage swung from −0.208 to +0.336 pp across draw labels. Only 25 of 359 transfer images contributed nonzero values to the coverage contrast—one bed image alone added +0.046 pp, exceeding the net mean—and only 37 contributed to column choice, so both contrasts hinge on very few changed predictions.

### 8.2   Distribution of outcomes across accepted edits

@title Table 5. Outcome breakdown for two-context edits.

[ACTIVE]

@cap Better, tied, and worse count positive, zero, and negative transfer among accepted edits only; Break > 1% counts all trials above that non-target rate. Net fixes averages feedback gain out of four, including retained heads.

Because greedy outcomes repeat across seeds, one set of 30 two-context draws summarizes all trials: 23 kept the initial head, three improved transfer, and four hurt it. Across those 30 trials there were 18 fixes against 15 breaks on bed and seven against eight on car, explaining how a tiny positive mean can coexist with more losing edits than winning ones.

---
## 9   Discussion and conclusion

At four corrections, broader feedback gave no reliable average transfer gain, masking opposite movements on bed and car. Optimizing worst-context loss change improved the average modestly while still allowing losses in one target context, so target environments should be monitored separately before adopting an edit.

### 9.1   Scope, controls, and follow-up design

All three random schedules outscored two-context greedy on average (+0.028, +0.066, and +0.102 pp vs. +0.018 pp), though they passed selection more often and broke more non-target predictions. Because this contrast includes the accept-or-reject decision, it does not show random coordinates are intrinsically better.

Prompt semantics also require caution: on training data, the six context prompts ranked matching-tag images with AUROCs from 0.632 (wall) to 0.887 (bed), offering modest semantic evidence given incomplete tags and correlated prompts. More broadly, these results reflect one frozen encoder, one dataset, one pair of held-out contexts, and a single development threshold; extending the protocol to additional datasets, sparsity levels, and full transfer–damage frontiers remains for future work.

A stronger follow-up would use independent error pools, additional held-out targets, and draws matched on both initial confidence and class, while repeating head training on resampled training splits to measure training-data variance that reinitialization misses.

### 9.2   Reproducibility

The 11,400 fits took 26.7 minutes on four CPU threads (float32, cached GPU-extracted CLIP features). Following an internal post-pilot analysis plan, I verified all 11,400 updates, 49,000 scores, and 4,000 choices before scoring the 1,422 held-out images once.

Seed 0 reproduced all 250 historical choices, same-backend replay matched saved logits identically (earlier cross-backend checks showed minor floating-point drift on 780 candidates with identical class predictions), and a separate script verified all 32,000 count rows and 20,000 bootstrap estimates (10,000 shared resamples across two contrasts).

### 9.3   AI assistance

I established the overall project framework and led the iterative research workflow—defining the core questions, proposing new follow-up ideas and optimization angles, evaluating and revising every experimental design, and making all final scientific decisions. Within this loop, AI tools assisted with drafting candidate plans, implementing and running code, analyzing results, generating figures, and editing prose. I take full responsibility for all submitted material.

---
## References

[REFERENCES]
