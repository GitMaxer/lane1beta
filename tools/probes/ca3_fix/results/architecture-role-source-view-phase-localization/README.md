# Stage115 — disjoint source views improve measured phase coverage, not native generalization

Detached paired analysis of actual Stage104 and Stage111 observed first-free and legitimate TRAIN STOP reads for identical original 24 cases. Historical original raw decisions and first read SHA exactly match, all actual first feature hashes unchanged in both true W interventions and Stage111 true W rollback verified. The added eight disjoint TRAIN source views are not crossed heldouts. All 16 original crossed heldout rows are used only for evaluation, no optimization or trajectory fitting.

| On 16 crossed heldout actual first reads | Original TRAIN views | +8 disjoint TRAIN source views |
|---|---:|---:|
| Nearest legitimate TRAIN STOP closer than nearest TRAIN first | 12 | 4 |
| Median nearest TRAIN first cosine | 0.87467 | 0.90009 |
| Median nearest TRAIN STOP cosine | 0.90870 | 0.90870 |
| Native true-fit immediate EOS | 16 | 12 |
| Native true-fit median target − EOS score | -3.21180 | -1.98333 |
| Native true-fit exact heldouts | 0/16 | 0/16 |

Stock median target − EOS was -1.70871, 2/16 immediate EOS, 4/16 exact. Added source views improve actual coverage of first phase and reduce EOS misclassification vs original true-fit; no exact heldout recovery and still worse than stock. This associates phase coverage deficit with a substantial part of the erroneous STOP generalization, does not establish a causal feature-space classifier or a universal phase mechanism. Next prospective test: let the genuine phase signal condition a train-only learned source representation before readout, preserving source and STOP physics, matched sham and source-view non-regression. No new native observations, ticks or updates in this package.

Reproduce: `python audit.py ../architecture-ach-role-context-dual-phase-margin/2273-context-main.jsonl.gz ../architecture-ach-role-context-source-view-margin/2273-context-main.jsonl.gz`.
