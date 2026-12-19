# When Does Explanation-Guided Model Repair Generalize Across Environments?

@by Junqi Mao   /   New York University   /   CSCI-GA 3033 Honors Machine Learning   /   Fall 2026

## Abstract

Can spreading four corrections across two contexts improve a classifier on images from a third? I tested four-feature edits to a CLIP-based cat–dog classifier on MetaShift. Across 50 feedback sets and ten initializations, broader feedback changed accuracy by +0.219 percentage points on bed images and −0.133 on car images. The equal-context difference was +0.043 points (97.5% paired image interval [−0.141, +0.255]). For two-context feedback, transfer with gradient selection minus transfer with random selection was −0.047 points [−0.247, +0.134]. Neither comparison establishes a reliable average advantage. Yet across all six feedback pairs, broader coverage never hurt bed accuracy and never helped car accuracy. Coverage estimates varied across feedback draws and were identical across initializations.

## 1   Introduction

A cat classifier mistakes a dog near a window for a cat. With four corrections to spend, should we collect more errors near windows or use half the budget on a second setting? A successful edit should also help on dogs in cars without causing new mistakes elsewhere. That last requirement makes repair a problem of generalization.

My proposal predicted that broader feedback would favor edits that transfer. I ask three questions. Does broader feedback improve transfer at a fixed budget? Does editing a few named features help more than retraining the last layer? Does optimizing for the least improved feedback environment limit damage elsewhere? I also replace gradient-based feature choice with random choice to isolate what the selection rule contributes.

## 2   Background

Concept bottlenecks expose intermediate attributes for inspection and intervention [1]. Post-hoc bottlenecks extend this idea to pretrained representations [2]. I edit global classifier weights on a fixed set of text similarities. COAR uses component attributions to guide edits [3]. Here a simple gradient ranks candidate columns, which makes a matched random control possible.

Last-layer retraining can itself improve group robustness [4], so I include dense updates in the same feature space. Group distributionally robust optimization motivates protecting the worst group [5]. My objective measures the largest change in loss across the observed feedback contexts, relative to their different starting losses. Because subpopulation shifts can reward different choices of metric [6], I report transfer, newly broken predictions and the weakest class–context cell together.

---
## 3   Data and feedback

### 3.1   What counts as an unseen environment?

MetaShift groups real images by context [7]. I used a cat–dog subset, excluding IDs listed for both labels. Seven reviewed near-duplicate pairs were merged, leaving 3,888 images. I assigned each image one context, prioritizing bed and car over the four repair contexts and favoring rarer tags within each tier. Full tag lists, including merged tags, confirmed that no image with a bed or car tag entered the feedback, reference or development sets.

@title Table 1. Which images can influence a repair?

[DATA]

@cap Each image appears in one split. The four repair contexts are wall, window, ground and table. “Other” denotes images assigned to none of the six named contexts.

Bed and car are unseen during repair. Initial training includes 120 images assigned to bed and 117 assigned to car. Both words also occur in the concept bank. A repair that transfers here can exploit information the original classifier already had.

### 3.2   Why the budget fell to four

My proposal specified 16, 32 or 64 errors. The concept head made only 47 mistakes among 551 screened images. Only one of 33 proposed budget–context combinations was feasible. In that pilot, with 16 errors across four contexts, none of 54 candidates met both development criteria. I reduced the budget and added smaller edit strengths before final testing. The pilot does not separate those changes.

A single-context draw (q = 1) uses two cats and two dogs. With two contexts (q = 2), each supplies one of each. Only two misclassified dogs are available in the ground context. The four singletons and six unordered pairs each get five draws without replacement within a draw. The 50 distinct sets reuse 42 images across 200 slots. One image appears 15 times.

All methods see identical IDs within a draw. The visual head is wrong on 163 of the 200 slots. Mean confidence of the mistaken concept head is 67.5% for singletons and 66.5% for pairs. Class balance is exact, but confidence and image identity vary. Feedback uses existing labels. Finding four errors still requires screening the larger pool.

---
## 4   Models, updates and selection

### 4.1   Two starting points

Frozen CLIP ViT-B/32 [8] yields a normalized 512-dimensional image vector. I use this vector or its cosine similarities to 64 prompts such as “a photo of a cat.” The bank covers classes, attributes and contexts. I standardize on training images alone, then fit separate linear softmax heads with 500 full-batch Adam steps, learning rate 0.02 and weight decay 0.01.

I fixed regularization and varied only initialization (seeds 0–9). All ten supported every feedback condition. For each head the seeds gave identical labels on all 2,466 non-test images. The concept head got 1,474/1,551 training and 168/182 development examples right. The visual head got 1,548 and 163 right.

### 4.2   What the edit optimizes

Let d(e) be edited minus initial mean cross-entropy on feedback from context e. For a weight update U and bias update v, I minimize

[LOSS]

@cap T takes the mean or maximum of d(e). KL averages divergence from initial to edited class distributions on the reference set. The squared norms sum the squared parameter changes. Fixed bias sets v to zero.

Dense edits update all columns, with free or fixed bias on concepts and free bias on visual features. Sparse edits freeze the bias. In each of four rounds, greedy adds the remaining column with largest gradient norm, resets Adam and updates active columns for 40 steps. Both objectives share fits for one context.

Three random controls draw four distinct columns in sequence and use the same pooled sparse optimizer. Each schedule is shared across initializations and penalties. I select updates separately and average the three outcomes. Every fit uses 160 Adam steps at learning rate 0.02. Sparse methods also compute four selection gradients.

### 4.3   When to keep an edit

For each reference weight (0.1, 1, 10), scale the fitted update by 0, 0.25, 0.5 or 1. Require positive mean gain over eight equally weighted context–class cells and at most 1% of initially correct development predictions lost. Either head can lose just one. Maximize gain, then prefer fewer losses, smaller update norm and earlier grid order. If none qualifies, keep the initial head. All primary averages include these decisions.

@key An edit can pass without increasing the number correct

The first accepted two-context greedy edit (seed 0, wall and window, draw 3) selected book, puppy, water and fence. It corrected a cat near a window but introduced an error on a dog near a wall. Their cells had 18 and 19 images. The gain was 100 × (1/18 − 1/19) / 8 = 0.037 percentage points (pp). The break rate was 1/168, or 0.60%.

---
## 5   Why selection needs a separate test

Selecting an edit and evaluating it on the same sample can overstate performance [9]. Here the rule guarantees a nonnegative development gain. A single correction in the smallest cell contributes 0.83 pp to that score. A correction in the largest contributes just 0.30 pp. The 1% constraint also turns on individual predictions.

### 5.1   A retrospective check on initialization 0

I held out each of the four development contexts in turn, selected on the other three and combined the omitted predictions to compute the original eight-cell gain. I also repeated this procedure on 100 random partitions matching the fold sizes of 57, 40, 48 and 37. The candidate fits stay fixed. A different update can win in each fold.

@title Figure 1. Mean development gain under three selection procedures (pp)

[HISTORY]

@cap Each mark averages 20 or 30 feedback sets. Mixed folds also average 100 partitions. All three procedures use the same 182 development images. The four-context reference set stays fixed.

All four concept methods lost accuracy on average under both split procedures at both coverage levels. With two contexts, pooled sparse gain moved from +0.301 pp on the selection sample to −0.165 pp under context rotation and −0.275 pp with mixed folds. The visual head retained +0.125 pp under rotation, but broke 1.104% of its initially correct predictions.

### 5.2   What this check establishes

A decline appeared even when folds mixed contexts. The smaller selection sets and changing group composition prevent a clean attribution to context shift. Feedback or reference data can still come from an omitted context. These folds diagnose reuse of the development sample. The following experiment evaluates one fixed decision per method and draw on separate images.

The seed-0 results were known when I designed this extension. I recorded the two primary comparisons before the new fits and locked the selected models and scoring code before evaluating the reserved images once.

---
## 6   Main results on the reserved images

### Two comparisons fixed before evaluation

For each policy, I measure accuracy changes from its own initial head. Transfer gain averages the bed and car changes equally, giving each environment half the weight.

Contrast A measures coverage for pooled greedy editing. For each pair {a, b}, I subtract the mean of the two corresponding single-context gains from its two-context gain. Contrast B subtracts the mean of the three random schedules from the pooled greedy gain on the same two-context feedback. I weight all six pairs, five draws and ten initializations equally.

@title Figure 2. Paired differences in transfer gain (percentage points)

[PRIMARY]

@cap Squares average bed and car. Bars are paired 97.5% intervals. A is coverage and B is column choice.

Broader feedback helped on bed (+0.219 pp) and hurt on car (−0.133 pp). The average was +0.043 pp. Bed never declined across the six pair contrasts and car never improved. Gradient selection trailed random selection by 0.047 pp overall, mostly due to car. Both intervals include zero. Neither establishes an advantage or equivalence.

@title Table 2. Do the same comparisons hold across feedback pairs?

[PAIRS]

@cap All values are percentage points. The same singleton contributes to three pairs. The six rows are related comparisons over fixed environments.

I averaged paired correctness differences per image, then resampled images within bed and car separately. Both contrasts share 10,000 resamples. The 1.25th and 98.75th percentiles give two-sided 97.5% intervals, with a Bonferroni adjustment for two comparisons. They condition on these fitted models, draws and contexts.

---
## 7   Where corrections and damage occur

The concept head initially classified 183/197 seen, 166/183 bed, 160/176 car and 815/866 other images correctly. The corresponding visual counts were 179, 164, 161 and 812. The weakest cell for both heads was car–cat (40/53 and 46/53). The other cells contained 108 bed cats, 75 bed dogs and 123 car dogs.

@title Table 3. Accuracy changes and damage by policy and feedback coverage

[METHODS]

@cap Edits = updates retained / trials. Greedy and Worst are pooled and worst-context sparse edits. Dense rows use concept inputs. Random averages three schedules. Break is the percentage of initially correct Other images made wrong. All gains are in pp. Dev weights eight cells equally. Min tracks the change in the lowest accuracy across four transfer cells, averaged over trials.

### 7.1   Do four columns beat retraining?

With two contexts, greedy gained 0.018 pp. Dense concept updates gained 0.017 pp with fixed bias and 0.075 pp with free bias. Greedy broke fewer non-target predictions than either. The visual head gained 0.079 pp, but started from different predictions and broke 0.460% on average. Sparse editing showed no clear advantage at comparable damage.

### 7.2   Does protecting the worst feedback context help?

With two contexts, optimizing the worst feedback loss change raised mean transfer from +0.018 to +0.045 pp and reduced non-target break from 0.078% to 0.063%. It helped on car relative to greedy but hurt on bed. Its weakest-cell accuracy still fell slightly. This is a descriptive comparison between objectives with different acceptance rates.

For two-context greedy edits, 380 previously wrong non-target decisions became right, while 190 of 244,500 initially correct decisions became wrong. These counts reuse the same 866 images across 300 trials. On the transfer test, the example from page 3 corrected two bed images but introduced three errors. It corrected one car image and introduced one error.

---
## 8   How much evidence is independent?

### 8.1   Reinitialization and feedback sampling

For each head the ten initializations yielded different weights but identical test predictions before repair. Across 400 combinations of method and feedback set (counting random schedules separately), 399 kept the same grid choice and 395 gave identical predictions on every transfer image. Both primary estimates were identical across initializations. These repeats provide limited independent evidence.

@title Table 4. How much do the contrasts move when one index varies?

[SENSITIVITY]

@cap Each range holds one index fixed and averages over the other two. Draw labels index runs with different images across conditions. The lower four rows compare two-context gains. These are descriptive ranges in pp.

Coverage ranged from −0.208 to +0.336 pp across draw labels. Only 25 of 359 transfer images made a nonzero contribution to the average coverage contrast. One bed image alone contributed +0.046 pp, slightly more than the net estimate. Only 37 images contributed to the column contrast. The two contrasts rest on very few changed predictions.

### 8.2   What the average hides

@title Table 5. Outcomes when two contexts supply the four errors

[ACTIVE]

@cap Better, tied and worse count positive, zero and negative transfer among accepted edits only. Break > 1% counts all decisions above that non-target break rate. Net fixes gives the average increase in correct feedback predictions out of four, including decisions to keep the original head.

For greedy editing, the same transfer outcomes repeat across seeds. Of 30 two-context draws, 23 kept the original head, three helped and four hurt. Across one set of 30 trials there were 18 fixes against 15 breaks on bed and seven against eight on car. Those few changes explain why a small positive mean coexists with more losing than winning edits.

---
## 9   Discussion and conclusion

With four corrections, broader feedback gave no reliable average transfer advantage. The small mean concealed opposite movements on bed and car. Optimizing the worst change in feedback loss improved the average slightly while still allowing losses in one target context. For a deployment where such losses matter, I would report each target separately before choosing an edit.

### 9.1   What the controls can establish

All three random schedules gained more on average than greedy editing with two contexts (+0.028, +0.066 and +0.102 pp versus +0.018 pp). Random edits passed selection more often and broke more non-target predictions on average. This comparison includes the decision to edit. It cannot establish that random coordinates are intrinsically better.

The prompt names themselves need scrutiny. On training images, the six context prompts ranked images carrying the matching tag above other images with AUROCs from 0.632 for wall to 0.887 for bed. Tags may be incomplete and prompts correlated. These retrieval checks provide limited evidence about semantics.

The smaller feedback budget made the paired experiment feasible. This study covers one encoder, one dataset and one fixed pair of transfer contexts. I did not test Waterbirds, complete the two-rater concept audit, rotate the feature basis, fit a dense worst-context baseline, vary sparsity or remove preservation. The grid selects a policy at one development threshold. It does not trace a full transfer–damage curve.

A more informative next experiment would collect independent error pools and reserve additional target contexts. Within each pool, match singleton and pair draws on initial confidence as well as class. Hold the development rule fixed and repeat training on independently sampled training sets. This would test sensitivity to which examples trained the head, a source of variation initialization alone cannot capture.

### 9.2   Reproducibility

The repair fits took 26.7 minutes on four CPU threads using float32 and cached CLIP features. The earlier encoder pass used a GPU. After the pilot I recorded an internal plan. I verified the saved updates from 11,400 fits, 49,000 grid and baseline scores and 4,000 choices before scoring 1,422 test images once. The study had no public preregistration.

The seed-0 run reproduced all 250 historical choices. A prior cross-backend check exceeded tolerance for 780 candidates with unchanged class labels. This remains unresolved. The new same-backend replay matched saved logits exactly. A separate implementation checked 32,000 rows of counts and all 20,000 bootstrap estimates from stored scores.

### 9.3   AI assistance

I used AI assistance for the literature review, experimental design, coding, execution, analysis, verification, figures and writing. This includes the separate verification implementation. No stage listed here was completed entirely without AI assistance.

---
## References

[REFERENCES]
