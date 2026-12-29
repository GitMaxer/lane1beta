# Wave71A — native results (two seeds)

Research only. [Run 52542245004](https://github.com/GitMaxer/lane1beta/actions/runs/52542245004), commit `218a8f1c96312148a08772925994250db0c27a87`. Both seeds passed 86 kernel/regression tests and one native experiment (174 executions). Native runtime primary 338.61s, replication 544.58s. Physical ticks 7776 each, evaluated ticks 9908 / 11072. Both endpoint comparisons returned MATCHED_ORIGIN_COMPONENTS, with exact rollback. No release.

| Measure | Primary | Replication |
|---|---:|---:|
| Paired contacts / exact origin-closed | 314 / 314 | 292 / 292 |
| Mixed closed | 274 | 265 |
| Fresh post component contacts | 19 | 13 |
| Carried component contacts | 314 | 292 |
| Matched slow L1 target | 0.0355031034 | 0.0513734748 |
| Fresh factor | 0.4694787103 | 1 |
| Carried factor | 1 | 0.9141941841 |
| Actual fresh slow / fast L1 | 0.0355031006 / 0.0355030960 | 0.0513734748 / 0.0513734785 |
| Actual carried slow / fast L1 | 0.0355031034 / 0.0355031025 | 0.0513734533 / 0.0513730364 |
| Stock fresh paired sum perturbation L1 | 7.45e-9 | 7.45e-9 |
| Stock carried paired sum perturbation L1 | 1.86e-9 | 1.416e-6 |
| Aged fresh effective-mass interaction L1 | 0.01193605 | 0.01730505 |
| Aged carried effective-mass interaction L1 | 0.01195986 | 0.01734838 |

## Native comparator after aging

Each origin is compared with intact at identical replay endpoint. Cell counts are matched cell observations, not unique cells. All 6 comparisons per seed matched awake.

| Aged paired measure | Primary fresh | Primary carried | Replication fresh | Replication carried |
|---|---:|---:|---:|---:|
| Matched cell observations | 14848 | 14848 | 21504 | 21504 |
| Direct changed | 544 | 3288 | 534 | 4739 |
| Soma changed | 329 | 764 | 625 | 1611 |
| Margin changed | 367 | 785 | 669 | 1655 |
| Absolute margin shift sum (mV) | 0.00418472 | 0.00580597 | 0.01406097 | 0.01303864 |
| Mean absolute shift among changed cells (mV) | 1.14025e-5 | 7.39614e-6 | 2.10179e-5 | 7.87833e-6 |
| Supra crossings / spike differences | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Raw-score changes / comparable | 0/27 | 0/27 | 2/33 | 2/33 |

No committed choice or exact recall changed; aged train 3/4 primary, 2/4 replication (one unavailable), protected 0/6 both. Stock fresh vs carried shifted no comparator margins. Direct stock rounding effects in replication carried (299 changed cell observations) reached 12 dendrite observations, no soma or margin changes. Fresh shifts were larger conditional on a changed margin, but fewer observations shifted. Aggregate margin magnitude is not consistently improved by either origin, and spatial support and origin are confounded. Do not equate observed row reach to unique neurons or causal improvement of recall.

Wave72 preserves the baseline native post-row footprint while retaining sparse within-footprint capture where feasible. Same-prewrite uniform and capacity-only references permit a local matched-dose coverage contrast; full policy trajectories may diverge. Keep Wave71 same-endpoint origin probe for the new coverage arm.

## Verified artifacts

Primary [artifact 18153402437](https://github.com/GitMaxer/lane1beta/actions/runs/52542245004/artifacts/18153402437), SHA256 `2b813f3a5f9e472bb4630873145178c456e9dc1bac6bb344cdadc6b2b5a66df9`.
Replication [artifact 18153413483](https://github.com/GitMaxer/lane1beta/actions/runs/52542245004/artifacts/18153413483), SHA256 `81e4ec38f6905d110e309e97993486f1f6ab6d802674fc21d8f7795b7a73e35a`.
Downloaded archives matched provider digests.
