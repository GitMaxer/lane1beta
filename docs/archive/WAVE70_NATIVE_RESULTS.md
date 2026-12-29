# Wave70 — native results (two seeds)

Research only. [Run 52532488315](https://github.com/GitMaxer/lane1beta/actions/runs/52532488315), commit `4413987b627fd9d664316981cc3f5e49301c3786`. Both seeds passed 77 regression/kernel tests and one native experiment each (156 test executions). Runtime of native experiment primary 342.03s, replication 463.22s. Physical ticks 5728 each; evaluated ticks 9360/10416. Artifacts downloaded and SHA256 verified.

| Measure | Primary | Replication |
|---|---:|---:|
| Concentrated captures / fresh captures | 5/6 | 4/6 |
| Uniform prewrite post contact count in leverage arm | 147 | 96 |
| Focused actual post contact writes | 19 | 13 |
| Focused post target shortfall L1 | 4.842877388e-8 | 7.450580597e-8 |
| Leverage arm actual post transfer L1 | 0.0756223751 | 0.0513734785 |
| Baseline arm actual post transfer L1 | 0.0739061311 | 0.0483873803 |
| Leverage arm actual total transfer L1 | 0.1165476593 | 0.1228839704 |
| Baseline arm actual total transfer L1 | 0.1241160666 | 0.1083556456 |
| Baseline certified paired contacts | 314 | 292 |
| Leverage certified paired contacts | 314 | 292 |
| Baseline mixed-origin contacts | 290 | 286 |
| Leverage mixed-origin contacts | 274 | 265 |
| Exclusive fresh-post contacts (both arms) | 0 | 0 |
| Baseline aged pair matched cell observations | 16384 | 21504 |
| Leverage aged pair matched cell observations | 14848 | 21504 |
| Baseline aged pair margin L1 (mV) | 0.0225258 | 0.0275955 |
| Leverage aged pair margin L1 (mV) | 0.0157585 | 0.0313683 |
| Baseline aged pair changed comparator margins | 2408 | 2808 |
| Leverage aged pair changed comparator margins | 1318 | 2504 |
| Baseline and leverage aged paired supra/spike changes | 0 | 0 |

All matched awake in each factorial. Exact train recall baseline 2/4 on both, leverage 3/4 and 2/4; protected 0/6 in all. No committed choice or exact recall changed under paired reversal. Aged paired raw-score differences baseline 1/30 and 0/33, leverage 0/27 and 2/33. Crucially cross-policy capture schedule, total L1, fresh post L1 and support L1 differ; do not identify the difference in recall or paired margin as a causal effect of concentration.

The within-capture prewrite uniform counterfactual and sparse mass dose are matched, so sparse physical capture is established. Whole-pair endpoint reversal mixes fresh post, fresh support and carried origins; none of the four endpoints has an exclusive fresh-post contact. This is a material obstacle to origin attribution. Wave71 tests an additive component reversal restricted to exact native paired endpoint closure, at matched positive mass, including certified mixed contacts. It is not a reconstruction of a no-origin trajectory.

## Artifacts

Primary [artifact 18150556902](https://github.com/GitMaxer/lane1beta/actions/runs/52532488315/artifacts/18150556902), SHA256 `1a6f5cbe24d2dd15e7549cf8538d411d7e9d1df26383e843f0e71e8603a72966`.

Replication [artifact 18150376417](https://github.com/GitMaxer/lane1beta/actions/runs/52532488315/artifacts/18150376417), SHA256 `313bf07530cdbd5f9cbbc483e0a0ab9d4da27b2ef7300ca6a41905502f586ca5`.

Release remains false.
