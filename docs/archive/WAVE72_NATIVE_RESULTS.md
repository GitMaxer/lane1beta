# Wave72 — native postsynaptic coverage results

Both independent seeds passed 93 kernel/contract tests and one native experiment each (188 executions total). Tested commit `efbe970dc153cb10494c19736edcda21c0ed2e1f`.
[Actions run 52545966398](https://github.com/GitMaxer/lane1beta/actions/runs/52545966398).
Primary job 162575634494 and replication job 162575634683. ZIPs downloaded and SHA-256 verified against Actions.

| Artifact | ID | SHA-256 |
|---|---:|---|
| wave72-native-primary | 18156996036 | 9e683dc9707929efa8dff8e9a2f1b32055105b4c01f27413ddb269ddcc19320f |
| wave72-native-replication | 18156303763 | 0e146b4d4cededc6e99a15626f2b5b3c0bd592f1c608fda703e6f833df6f648c |

JSON path `arms.fixed.coverage_concentration.experiment`. Local profile
`coverage_comparison.same_prewrite`; endpoint `capacity_branches.paced_post_coverage.aging_factorial`.
Physical residual ticks 7824 each; executed eval 10808/12182; exact source restored.

| Metric | Primary (19/20) | Replication (29/30) |
|---|---:|---:|
| Same-prewrite captures | 6 | 6 |
| Concentrated / no row headroom | 3 / 3 | 3 / 3 |
| Uniform post contact writes | 137 | 96 |
| Capacity-reference contacts/rows | 18 | 13 |
| Coverage contact writes | 85 | 63 |
| Coverage rows / uniform rows | 85 / 85 | 63 / 63 |
| Sum normalized row TV, capacity reference | 2.9882141203 | 2.1070050804 |
| Sum normalized row TV, coverage | 0.5240583402 | 0.2587687297 |
| Actual coverage fresh post L1 | 0.07225598767 | 0.05578943808 |
| Coverage shortfall L1 | 2.51457e-8 | 3.35276e-8 |
| Paired closed contacts | 314 | 292 |
| Mixed closed contacts | 273 | 278 |
| Matched origin target slow L1 | 0.04290815629 | 0.05578943808 |
| Stock paired native sum difference L1 | 0 | 5.587935e-9 |
| Stock paired effective difference L1 | 0 | 7.450581e-9 |
| Aged paired native sum difference L1 | 0.02638836834 | 0.03002619324 |
| Aged paired effective difference L1 | 0.03958277241 | 0.04503883608 |
| Aged paired matched comparator observations | 17408 | 25088 |
| Aged paired stock direct changed | 6759 | 8330 |
| Aged paired margin changed | 2322 | 4190 |
| Aged paired spike changes | 0 | 0 |
| Aged origin fresh-post margin changed | 1165 | 2122 |
| Aged origin carried margin changed | 1084 | 2295 |
| Aged origin spike changes (both) | 0 | 0 |

All six profiles per seed matched local post mass and preserved the original
nonzero post rows. Row/write counts are across captures, not unique neurons.
Aged comparator observations are repeated observations, not independent samples.
Across different capacity policy histories the actual capture schedule, total,
post and support mass did NOT match. Capacity-only vs coverage margin counts
(1318 vs 2322 and 2253 vs 4190) and L1 (0.0157585 vs 0.0215073 and
0.0309334 vs 0.0553894 mV) are descriptive only, not a causal quality improvement.

Coverage paired aged intact train exact: 2 correct, 1 incorrect, 1 unavailable
(primary); 0 correct, 1 incorrect, 3 unavailable (replication). Protected:
0/6 correct in both, three unavailable in replication. Pair reversals did not
change any of these outcomes or decisions; no retention rate is defined when
there were no initially correct cases. Coverage is not evidence of improved
recall. The stock cancellation and partial aging unmasking motivate Wave73
compartment separation, while preserving all qualification and budget gates.
No release authorization.

## Free recall output

Literal JSON-encoded responses and native statuses at the coverage autonomous-FF intact endpoint (identical after full pair reversal); no normalizing or filling unavailable cases.

| Seed | Case | Status | Response (JSON) |
|---|---|---|---|
| primary | `protected/a` | incorrect | `""` |
| primary | `protected/b` | incorrect | `""` |
| primary | `protected/dev-48ea09fa73bbaaf5280f06a33208f2c58a453959b67a6e3618b31a583f583065` | incorrect | `"Agent 3."` |
| primary | `protected/dev-a8106e554b681c3b3ac917d658e2e3182c2e31d38a56260dc6c9df63a3cf9326` | incorrect | `"Person 4."` |
| primary | `protected/reserve-15d2e72121be0d83a25b2f6251622cdb6ee0c19c82fe4507109b9708a6065dac` | incorrect | `""` |
| primary | `protected/reserve-b2b1891c5d2304cb1acde044c3b523c320ec3224e75917222bd90f4431eb2d3d` | incorrect | `"Agent.."` |
| primary | `train/2c5cb9b1f9d380116e5ee626fc35c77920e401c1dfc99a56b0ea8066cc20211a` | incorrect | `"Agent.."` |
| primary | `train/e7a9835b861d80e3276acf01a44ff2df46ceee97fdeba023d5f93e26539fad13` | unavailable | `"Person"` |
| primary | `train/2ec9a94d210e1cfdabd8a3504e893c7ecada5c5a5e6eb49af0af10c628b8fd3e` | correct | `"Agent 3."` |
| primary | `train/7ff277304bbaaf330292447e303e5b535b497557e605560bc562de5ff8a2a5cb` | correct | `"Person 4."` |
| replication | `protected/a` | incorrect | `"."` |
| replication | `protected/b` | incorrect | `"."` |
| replication | `protected/dev-48ea09fa73bbaaf5280f06a33208f2c58a453959b67a6e3618b31a583f583065` | incorrect | `"Person.."` |
| replication | `protected/dev-a8106e554b681c3b3ac917d658e2e3182c2e31d38a56260dc6c9df63a3cf9326` | unavailable | `"Person."` |
| replication | `protected/reserve-15d2e72121be0d83a25b2f6251622cdb6ee0c19c82fe4507109b9708a6065dac` | unavailable | `"Person."` |
| replication | `protected/reserve-b2b1891c5d2304cb1acde044c3b523c320ec3224e75917222bd90f4431eb2d3d` | unavailable | `"Agent."` |
| replication | `train/2c5cb9b1f9d380116e5ee626fc35c77920e401c1dfc99a56b0ea8066cc20211a` | unavailable | `"Agent."` |
| replication | `train/e7a9835b861d80e3276acf01a44ff2df46ceee97fdeba023d5f93e26539fad13` | unavailable | `"Person 2"` |
| replication | `train/2ec9a94d210e1cfdabd8a3504e893c7ecada5c5a5e6eb49af0af10c628b8fd3e` | incorrect | `"Agent.."` |
| replication | `train/7ff277304bbaaf330292447e303e5b535b497557e605560bc562de5ff8a2a5cb` | unavailable | `"Person 4."` |
