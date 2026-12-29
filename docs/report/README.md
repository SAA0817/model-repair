# Which four mistakes should we correct?

Junqi Mao, NYU, CSCI-GA 3033, Fall 2026

**Revised report** · [PDF](Junqi_Mao_Model_Repair_Revised.pdf) · [Editable Word copy](Junqi_Mao_Model_Repair_Revised.docx) · [Related papers](../related-work.md) · [Original course report](../../Repair-Final/output/pdf/Junqi_Mao_Model_Repair_Final.pdf)

## Abstract

Suppose I can give a cat–dog classifier four examples it got wrong. Should all four photos come from one setting, such as a window, or should I split them across two? I tested both strategies on MetaShift. I set aside photos tagged “bed” or “car” during repair to see how well the corrections carried over to other settings.

Splitting the corrections helped on bed photos by 0.219 percentage points on average and hurt on car photos by 0.133 points. Giving the settings equal weight left a difference of just +0.043 points. The 97.5% interval ran from −0.141 to +0.255 points. I found no reliable advantage for either way of allocating the four corrections.

## 1. One more cat right, one more dog wrong

I gave the classifier two mistakes from photos tagged “wall” and two from photos tagged “window.” The proposed repair corrected two of the four. Should I keep it for future photos?

| Pictures | Total | Fixes | New errors | Net correct |
| --- | ---: | ---: | ---: | ---: |
| Four corrections | 4 | 2 | 0 | +2 |
| Development | 182 | 1 | 1 | 0 |
| Bed test | 183 | 2 | 3 | −1 |
| Car test | 176 | 1 | 1 | 0 |

**Table 1.** One accepted repair. A fix turns a wrong answer into a correct one. A new error does the reverse. Only the development images counted toward the decision to keep this change.

On a separate set of photos used to choose a repair, the classifier got one more cat right in the window group and one more dog wrong in the wall group. It still got 168 of 182 right. Why did my rule accept the change?

The rule gave equal weight to each combination of animal and setting. The window group contained 18 cats and the wall group 19 dogs. A gain of one in 18 slightly outweighed a loss of one in 19. On the bed and car photos the repair fixed three mistakes and introduced four.

This was the first repair accepted for a pair of settings in the first run. It illustrates why I counted **both fixes and new mistakes** in each setting.

## 2. What the classifier had already seen

I used MetaShift <sup>[1](https://arxiv.org/abs/2202.06523)</sup>, a collection of photos tagged with objects and settings. A “bed” tag can apply whether the dog is asleep on the bed or standing across the room. I use these tags to group pictures by setting.

### What I kept out of repair

I removed photos labeled as both cat and dog and merged seven pairs of near duplicates, leaving 3,888 photos. A photo could have several tags. I gave bed and car priority when assigning one setting to each photo and chose the rarer tag within a priority group. I checked the full tag lists for overlaps between repair and test settings.

| Image set | Photos | Purpose |
| --- | ---: | --- |
| Initial training | 1,551 | Train the two starting classifiers |
| Feedback pool | 551 | Find errors for feedback |
| Reference | 182 | Discourage changes to other predictions |
| Development | 182 | Choose a repair or keep the original |
| Same settings | 197 | Test on the four repair settings |
| Transfer | 359 | Test on 183 bed and 176 car photos |
| Other | 866 | Count fixes and new errors elsewhere |

**Table 2.** Each photo appears in one row. The four repair settings were wall, window, ground and table. “Other” covers photos outside the six named settings.

The initial training data included 120 bed and 117 car photos. Both words also appeared in the classifier’s vocabulary. **I excluded bed and car photos from every stage of repair.** This lets me ask whether corrections learned elsewhere help on familiar settings that supplied no feedback.

### Why four corrections?

I had planned to try 16, 32 and 64 errors. Screening 551 photos yielded just 47 mistakes by the main classifier. Only one of my 33 proposed combinations of budget and settings was feasible. In that pilot, none of 54 proposed edits passed the rule for keeping a repair.

I reduced the budget to four and allowed smaller edits before final testing. Changing both at once leaves open which mattered more. Every set included two cats and two dogs. In a split set I took one cat and one dog from each setting. Four single settings and six possible pairs, sampled five times each, gave 50 sets.

## 3. What changes in a repair?

CLIP <sup>[2](https://proceedings.mlr.press/v139/radford21a.html)</sup> turns a photograph into a list of numbers. I compared each photo with 64 short descriptions, including “a puppy” and “a book.” A linear classifier learns how much each match should count for cat or dog. A description gives each weight a name, though a high score for “a book” does not establish that a book is present.

### Who chooses the features?

Concept bottleneck models let people inspect or correct the attributes behind a prediction <sup>[3](https://proceedings.mlr.press/v119/koh20a.html)</sup>. In one MetaShift experiment, Yuksekgonul and colleagues knew which misleading concept to suppress <sup>[4](https://arxiv.org/abs/2205.15480)</sup>. My feedback supplied only the correct labels for four mistakes. The repair procedure chose which weights to change.

I changed the weights on four descriptions, adding one at a time. At each step I used the gradient to find where a small adjustment could most affect the training objective. I then updated all the weights chosen so far. Other studies estimate the effects of removing parts of a network <sup>[5](https://proceedings.mlr.press/v235/shah24a.html)</sup>. Here the gradient only guides the choice of what to try.

For the trial in Table 1 the procedure chose **book, puppy, water and fence**. Those names describe the features it used. They do not tell us why it misclassified the dog.

### When to keep the change

Every candidate faced two checks on 182 development photos. Average accuracy across the eight animal–setting groups had to improve. At most 1% of previously correct answers could become wrong. For this classifier, that allowed one new error. If no candidate qualified, I kept the original classifier.

| Where I measured the gain | Change in accuracy |
| --- | ---: |
| Same photos used to choose the repair | +0.301 |
| One setting at a time, excluded during selection | −0.165 |
| Separate photos drawn from a mix of settings | −0.275 |

**Table 3.** An early check using the first initialization and 30 sets of two-setting feedback. Each value is the average accuracy change in percentage points. I held the candidate repairs fixed and changed which development photos I used to choose and evaluate them.

Reusing photos for selection and evaluation can inflate an apparent gain <sup>[6](https://www.jmlr.org/papers/v11/cawley10a.html)</sup>. Scores fell even when I mixed the settings before splitting the photos. Fewer examples for choosing a repair could explain part of that drop. I locked all choices before the final test.

## 4. Did two settings help more than one?

For wall and window, I measured the effect of using two mistakes from each. I compared it with the average of two alternatives, four from wall alone and four from window alone. Each option used four corrections.

I repeated the comparison for all six pairs and included trials where I kept the original classifier. I averaged across feedback samples and initializations, giving bed and car equal weight.

![Of six pairs of settings, using two settings helped on five pairs for bed photos and hurt on five for car photos. Each remaining comparison tied.](transfer.png)

**Figure 1.** Accuracy difference in percentage points when four corrections came from two settings instead of one. Points to the right of zero favor splitting the corrections. Each row reuses the same test photos, and each single setting contributes to three rows.

### An average close to zero

Splitting feedback helped on bed photos in five pairs and tied in one. On car photos it hurt in five pairs and tied in one. The two changes largely canceled.

| Comparison | Bed | Car | Mean | Interval for mean |
| --- | ---: | ---: | ---: | ---: |
| One setting vs. original | −0.164 | +0.114 | −0.025 | — |
| Two settings vs. original | +0.055 | −0.019 | +0.018 | — |
| Two settings vs. one | +0.219 | −0.133 | +0.043 | [−0.141, +0.255] |
| Gradient vs. random | +0.006 | −0.101 | −0.047 | [−0.247, +0.134] |

**Table 4.** The first two rows compare repairs with the unchanged classifier. The last two compare repair strategies and give 97.5% intervals for their equal-weight means. All values are percentage points, rounded after averaging.

### Did choosing the features help?

With the same split feedback, I compared the gradient rule with three random ways of choosing four features. Each passed through the same selection process. The gradient rule trailed their average by 0.047 points. Both intervals include zero.

## 5. What the average leaves out

For each initialization, I tried 30 sets of split feedback with the four-feature gradient rule. In 23 cases I kept the original classifier. Of the seven accepted changes, **three improved accuracy on average across bed and car and four made it worse**. This pattern repeated across all ten initializations.

In those 30 decisions I counted 18 fixes and 15 new mistakes on bed photos, plus seven fixes and eight new mistakes on car photos. One photo could change its label in several trials. The size of each gain or loss explains why the average was positive even though more repairs hurt than helped.

### How much should we change?

Retraining the last layer alone can help underrepresented groups <sup>[7](https://proceedings.neurips.cc/paper_files/paper/2023/hash/265bee74aee86df77e8e36d25e786ab5-Abstract.html)</sup>. I compared the four-feature edit with updating the weights on all 64 descriptions. A separate classifier used CLIP’s 512 image features directly. All methods received the same feedback photos.

| What could change | Kept edits | Bed | Car | Mean | New errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four features by gradient | 70/300 | +0.055 | −0.019 | +0.018 | 0.078% |
| Four random features | 370/900 | +0.049 | +0.082 | +0.065 | 0.133% |
| All 64 features | 110/300 | −0.055 | +0.089 | +0.017 | 0.110% |
| All 64 and the bias | 100/300 | +0.018 | +0.133 | +0.075 | 0.155% |
| 512 visual features + bias | 210/300 | +0.291 | −0.133 | +0.079 | 0.460% |
| Four, protect worst setting | 100/300 | −0.058 | +0.148 | +0.045 | 0.063% |

**Table 5.** All methods use feedback from two settings. Gains are changes from each method’s own original classifier, in percentage points. The final column is the percentage of previously correct answers lost on 866 other photos. Random selection combines three schedules. Counts include all ten initializations.

With the starting preference for cat or dog (the bias) held fixed, updating four features gained 0.018 points and updating all 64 gained 0.017. Letting the bias change gave a larger gain and caused more new errors elsewhere.

### Does protecting one setting help another?

I also tried limiting the largest increase in loss among the feedback settings, adapting a strategy for worst-group performance <sup>[8](https://arxiv.org/abs/1911.08731)</sup>. It helped on car photos relative to the usual four-feature rule and hurt on bed photos. Its average gain rose to 0.045 points. The two rules accepted different numbers of edits, so this comparison describes the whole procedure, including the choice to keep the original classifier.

## 6. How much evidence do ten runs add?

I trained each type of classifier ten times. Within each type, the weights differed but the predictions before repair agreed on every test photo. After repair, the ten runs still agreed on all 359 bed and car photos in 395 of the 400 combinations of method and feedback set. Both comparisons in Table 4 came out the same every time.

### Which photos supplied the corrections?

The 50 feedback sets contained 200 slots but only 42 distinct photos. One appeared 15 times. There were only two misclassified dogs in ground photos. Drawing more sets from that pool often meant showing the classifier the same mistakes again.

| What varied | Values tried | Range in percentage points |
| --- | ---: | ---: |
| Starting weights | 10 | [+0.043, +0.043] |
| Feedback draw number | 5 | [−0.208, +0.336] |
| Pair of settings | 6 | [−0.028, +0.132] |

**Table 6.** Each range describes the two-setting advantage in percentage points. I fixed one index at a time and averaged over the other two. A draw number groups the corresponding samples across all settings. These ranges describe variation in the observed data.

I also checked how much the result depended on one test photo. Only 25 of the 359 bed and car photos contributed to the average difference between split and single-setting feedback. Omitting one of those photos moved the estimate from +0.043 to −0.002 points. I ran this sensitivity check after the test.

### What I would conclude

I expected broader feedback to help on both bed and car photos. The two estimates went in opposite directions, and too few predictions changed to establish a clear average benefit. The data also leave room for differences between the two strategies. I would want evidence from more settings before using this result to decide which mistakes to collect.

A more informative repeat would draw mistakes from independent pools and train on different samples of the original data. I would match the starting confidence of the mistakes across settings and keep more settings out of repair. Different measures can give different views of performance across groups <sup>[9](https://proceedings.mlr.press/v202/yang23s.html)</sup>. I would report fixes and new errors for each setting alongside the average.

## Methods and checks

### Training and editing

I held CLIP ViT-B/32 fixed and standardized inputs using training data alone. Each classifier used 500 full-batch Adam steps at learning rate 0.02 with weight decay 0.01. I varied only the initial weights, using seeds 0–9. The concept classifier got 166 of 183 bed photos and 160 of 176 car photos right before repair.

The repair objective combined three costs. The first was the change in cross-entropy on the four corrections, averaged across settings or evaluated at the largest increase. The second penalized changes in predictions on 182 reference photos using the average Kullback–Leibler divergence from the original distribution to the edited one. The third was 0.01 times the sum of squared changes to the weights and bias.

I used 160 Adam steps per fit at learning rate 0.02. For four-feature edits, I held the bias fixed, added one feature at a time and restarted Adam for 40 steps after each addition. For the random control I used three sequences of four distinct features.

### Selection and uncertainty

I tried reference penalties of 0.1, 1 and 10 and applied 0%, 25%, 50% or 100% of the fitted change. Among eligible edits I chose the highest development gain, breaking ties by fewer new errors, smaller parameter changes and then grid order. The feedback came from mistakes by the concept classifier. The visual classifier got 163 of those 200 cases wrong before repair.

After the pilot, I specified the two primary comparisons and froze the selected models and scoring code before evaluating the 1,422 test photos. I first averaged paired differences for each photo, then resampled photos within bed and car 10,000 times. The 1.25th and 98.75th percentiles give the intervals in Table 4, allowing for two comparisons. They measure uncertainty from the photos, keeping the fitted models, feedback sets and test settings fixed.

### Reproduction and AI assistance

The original experiment used 11,400 fits and 4,000 selection decisions. The repository includes the split records, saved predictions, scripts and the full tables. Replaying them requires no new model training.

I defined the research questions and made the final experimental decisions. AI tools assisted with literature review, planning, coding, execution, verification, analysis, figures and writing, including this revision.

[Project repository](../../) · [Reproduction guide](../reproduction.md) · [Checks for this edition](../../scripts/check_report.py)

## References

1. W. Liang and J. Zou (ICLR, 2022). [MetaShift: A Dataset of Datasets for Evaluating Contextual Distribution Shifts and Training Conflicts](https://arxiv.org/abs/2202.06523).
2. A. Radford et al. (ICML, 2021). [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html).
3. P. W. Koh et al. (ICML, 2020). [Concept Bottleneck Models](https://proceedings.mlr.press/v119/koh20a.html).
4. M. Yuksekgonul, M. Wang and J. Zou (ICLR, 2023). [Post-hoc Concept Bottleneck Models](https://arxiv.org/abs/2205.15480).
5. H. Shah, A. Ilyas and A. Madry (ICML, 2024). [Decomposing and Editing Predictions by Modeling Model Computation](https://proceedings.mlr.press/v235/shah24a.html).
6. G. C. Cawley and N. L. C. Talbot (Journal of Machine Learning Research, 2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html).
7. T. LaBonte, V. Muthukumar and A. Kumar (NeurIPS, 2023). [Towards Last-layer Retraining for Group Robustness with Fewer Annotations](https://proceedings.neurips.cc/paper_files/paper/2023/hash/265bee74aee86df77e8e36d25e786ab5-Abstract.html).
8. S. Sagawa, P. W. Koh, T. B. Hashimoto and P. Liang (ICLR, 2020). [Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization](https://arxiv.org/abs/1911.08731).
9. Y. Yang, H. Zhang, D. Katabi and M. Ghassemi (ICML, 2023). [Change is Hard: A Closer Look at Subpopulation Shift](https://proceedings.mlr.press/v202/yang23s.html).
