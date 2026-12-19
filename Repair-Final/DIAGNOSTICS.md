# Descriptive checks before test scoring

The original plan in PLAN.md governs the two primary comparisons. These descriptive tables and diagnostics are for interpretation only. Their code is included in the pre-test source hashes. Findings cannot change training, selection, frozen transfer endpoints, or the bootstrap.

- For eight exact prompt matches to existing tags (two labels and six contexts), compare training-only similarities of tagged and untagged images by AUROC with half weight for ties. For the six contexts also report within-class results. Absent tags can be missing annotations. This is a retrieval check, not a new annotation study. No concepts are screened out.
- Report confidence on the actual feedback slots (maximum softmax of the unmodified classifier). Confidence was not balanced. Development score, error frequencies, identical selections and test predictions across initializations are diagnostic.
- Average differences over each draw label (five), each initialization (ten) and each pair (six) separately. For coverage, subtract the paired singleton average. Compare gradient versus random, dense free/fixed and visual, plus worst versus pooled at two contexts. Report the other methods' coverage changes. The differences of different heads refer to their *gains* from their own starting points.
- Report positive, neutral and negative changes among selected edits and how often non-target break exceeds one percent. Counts include repeated measurements. Never drop fallbacks from a primary comparison. Conditional means among accepted edits describe different selected subsets and cannot isolate a mechanism.
- Historical seed-0 development cross-fitting is a retrospective diagnostic only. It is separate from the one-time held-out score file.
