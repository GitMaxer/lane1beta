# Wave73 — native selective fast clearance results

Both independent seeds passed 101 kernel/contract tests and one native experiment each (204 executions). Tested commit `b8ddc1bfd3f0d2a381188c503c98251c46321d8a`.
[Actions run 52552460779](https://github.com/GitMaxer/lane1beta/actions/runs/52552460779), jobs 162598080325 and 162598080499. ZIPs downloaded and SHA-256 verified against Actions.

| Artifact | ID | SHA-256 |
|---|---:|---|
| wave73-native-primary | 18158492143 | 62bf58835b7f7433d30629063bcb3cc9e70017a1fbd999d6b58240a2cc1bcf0d |
| wave73-native-replication | 18157894390 | c8505e9568e10801dbccc1b83054c585a144e235c29eafbf78783928abc93c82 |

JSON paths `arms.fixed.selective_clearance.experiment.capacity_branches.paced_post_coverage.aging_factorial` and `clearance_probe`, `paired_mass`, `threshold_comparisons`, `arms` therein. Exact source restored; 6800 residual physical ticks per seed; eval executed 10468/11740; experiment wall 536.56/324.30 s.

| Metric | Primary (19/20) | Replication (29/30) |
|---|---:|---:|
| Same-prewrite post contact writes before / after | 136 / 84 | 92 / 61 |
| Preserved post rows | 84/84 | 61/61 |
| Closed paired contacts | 314 | 292 |
| Eligible fresh-post clearance contacts | 81 | 58 |
| Certified fresh-post slow L1 | 0.071281292476 | 0.047532496974 |
| Extra removal cap | 0.017820323119 | 0.011883124243 |
| Actual extra L1, intact | 0.013072885384 | 0.008750639713 |
| Actual extra L1, reversed | 0.015471685086 | 0.010327961508 |
| Actual clearance writes, intact | 41472 | 29696 |
| Actual clearance writes, reversed | 41466 | 29690 |
| Stock paired effective L1 | 3.72529e-9 | 0 |
| Autonomous FF paired effective L1 | 0.038659230107 | 0.033039352857 |
| Selective FF paired effective L1 | 0.041815238306 | 0.035115431063 |
| Increase in paired effective L1 | 0.003156008199 | 0.002076078206 |
| Increase in paired sum L1 | 0.002103935927 | 0.001383949071 |
| Paired slow L1 difference change | 0 | 0 |
| Matched comparator observations selective paired | 14848 | 21504 |
| Autonomous paired margin changes | 1931 | 2771 |
| Selective paired margin changes | 1937 | 2857 |
| Selective-vs-autonomous intact margin changes | 1108 | 1107 |
| Spike changes in all five threshold comparisons | 0 | 0 |
| Exact train cases in each coverage mode | 2/4 | 2/4 |
| Exact protected cases in each coverage mode | 0/6 | 0/6 |

Both same-rate factorials matched awake, same starting paired dose and sealed support; actual absolute fast removal differed between histories as anticipated. No extra replay, tag/eligibility or protected weight changes. Counts are aggregate writes/observations rather than unique contacts/neurons except the explicitly certified-contact counts. At most two raw score rows changed in a comparison; no committed decision or response changed. There is physical signal separation but no evidence of improved recall; different wave-native histories are not a matched cross-wave causal comparison.

## Comparator opportunity (post-hoc observation, not actuation)

In `arms.selective_ff_intact.recall.*.wave69_threshold.positions[].rows[]`,
filter actual selected comparator cells with margin <= 0, stock_direct > 0,
`eligible` at direct drive, `refr_open` at comparator and not final `down`.
Primary/replication: 8838/9962 such observations, median negative margin
5.675870895/2.471828461 mV in magnitude, minimum positive gap
0.000450134/0.000839233 mV. Within 0.25 mV were 382/219,
within 0.05 mV 76/43; these are not required to overlap the certified replay support.
No post-hoc choice of target cells or forced threshold crossing is warranted.
Wave74 uses a predeclared bounded cue-overlap proposal without inspecting this
gap at runtime and compares local against diffuse excitation. No release authorization.

## Literal free responses

Source: coverage selective FF intact after aging (identical after paired reversal).
| Seed | Case | Status | Response (JSON) |
|---|---|---|---|
| primary | `protected/a` | incorrect | `""` |
| primary | `protected/b` | incorrect | `""` |
| primary | `protected/dev-48ea09fa73bbaaf5280f06a33208f2c58a453959b67a6e3618b31a583f583065` | incorrect | `"Person 4."` |
| primary | `protected/dev-a8106e554b681c3b3ac917d658e2e3182c2e31d38a56260dc6c9df63a3cf9326` | incorrect | `"Person."` |
| primary | `protected/reserve-15d2e72121be0d83a25b2f6251622cdb6ee0c19c82fe4507109b9708a6065dac` | incorrect | `""` |
| primary | `protected/reserve-b2b1891c5d2304cb1acde044c3b523c320ec3224e75917222bd90f4431eb2d3d` | incorrect | `"Agent.."` |
| primary | `train/2c5cb9b1f9d380116e5ee626fc35c77920e401c1dfc99a56b0ea8066cc20211a` | incorrect | `"Agent."` |
| primary | `train/e7a9835b861d80e3276acf01a44ff2df46ceee97fdeba023d5f93e26539fad13` | correct | `"Person 2."` |
| primary | `train/2ec9a94d210e1cfdabd8a3504e893c7ecada5c5a5e6eb49af0af10c628b8fd3e` | incorrect | `"Agent.."` |
| primary | `train/7ff277304bbaaf330292447e303e5b535b497557e605560bc562de5ff8a2a5cb` | correct | `"Person 4."` |
| replication | `protected/a` | incorrect | `"."` |
| replication | `protected/b` | incorrect | `"Agent."` |
| replication | `protected/dev-48ea09fa73bbaaf5280f06a33208f2c58a453959b67a6e3618b31a583f583065` | incorrect | `"Agent."` |
| replication | `protected/dev-a8106e554b681c3b3ac917d658e2e3182c2e31d38a56260dc6c9df63a3cf9326` | incorrect | `"Agent.."` |
| replication | `protected/reserve-15d2e72121be0d83a25b2f6251622cdb6ee0c19c82fe4507109b9708a6065dac` | incorrect | `"Person.."` |
| replication | `protected/reserve-b2b1891c5d2304cb1acde044c3b523c320ec3224e75917222bd90f4431eb2d3d` | incorrect | `"Agent.."` |
| replication | `train/2c5cb9b1f9d380116e5ee626fc35c77920e401c1dfc99a56b0ea8066cc20211a` | incorrect | `"Agent."` |
| replication | `train/e7a9835b861d80e3276acf01a44ff2df46ceee97fdeba023d5f93e26539fad13` | correct | `"Person 2."` |
| replication | `train/2ec9a94d210e1cfdabd8a3504e893c7ecada5c5a5e6eb49af0af10c628b8fd3e` | incorrect | `"Agent.."` |
| replication | `train/7ff277304bbaaf330292447e303e5b535b497557e605560bc562de5ff8a2a5cb` | correct | `"Person 4."` |
