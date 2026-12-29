# What information does a repair need?

[Read the report](report/) · [Check the numbers](reproduction.md)

A model may get a dog photo wrong because it relies on the surroundings. The correct label tells us the answer. It leaves open which part of the model to change, how to choose four useful mistakes and how to judge the repair.

## Who identifies the misleading feature?

In a controlled [MetaShift](https://arxiv.org/abs/2202.06523) experiment, [Yuksekgonul, Wang and Zou (ICLR 2023, Section 4.1)](https://arxiv.org/pdf/2205.15480#page=7) knew the misleading concept. For example, if dogs always appeared alongside tables in the training examples of tables, they could remove the weight linking “dog” to the table class. The next section of their paper separately examines human guidance.

Here the classifier receives the correct labels for four photos. The algorithm chooses four features by estimating how much a small change in each weight could improve its objective. In the [opening trial](report/#1-one-more-cat-right-one-more-dog-wrong), it chose book, puppy, water and fence. The names tell us what changed. They cannot establish what caused the mistakes.

## How should we spend four labels?

[LaBonte, Muthukumar and Kumar (NeurIPS 2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/265bee74aee86df77e8e36d25e786ab5-Abstract.html) study how to choose examples for retraining a classifier’s last layer with limited annotations. Their method uses mistakes or disagreements to find useful examples. Here all four examples were already mistakes for the concept classifier. I varied how many settings supplied them and let each procedure keep the original classifier. I also tried updating every weight. That control matters because a small gain from four weights could also arise from ordinary last-layer retraining.

## Which result should we trust?

[Cawley and Talbot (JMLR 2010)](https://www.jmlr.org/papers/v11/cawley10a.html) describe how model selection can inflate performance estimates. In an early check, the apparent gain was 0.301 percentage points on the same photos used to choose an edit. It fell to −0.165 when I excluded one setting at a time during selection. The number of selection images also changed, so that drop cannot be attributed to a shift in setting alone. I fixed the choices before scoring the final test photos.

[Sagawa et al. (ICLR 2020)](https://arxiv.org/abs/1911.08731) study models trained to reduce the largest loss across groups. In a separate comparison I limited the largest increase in loss among the settings supplying the four corrections. This leaves open what will happen on settings outside that set. Bed and car were present during initial training and excluded throughout repair.

In the main experiment, splitting the corrections helped on bed photos and hurt on car photos. The [six pairwise comparisons](../Repair-Final/results/primary_by_pair.csv) show how those changes nearly canceled. The interval for the average includes zero. Since the same test photos appear in each comparison, the six rows give six views of the same two test settings.

[Planned contrasts](../Repair-Final/results/primary.csv) · [Other update rules](../Repair-Final/results/methods.csv) · [Checks after the experiment](sensitivity.md)
