# Wave61 — Capacity-Aware Replay & Residual Eligibility Learning

Research / diagnostic only; not a release gate or an automatic policy selection. No master/checkpoint change. Source: Wave60 report and `fd765436cb57e06d7742ef5dcb36dcd73c5d48dd`.

## Motivation

Wave60 replicated paced replay across both independent seeds, but seed 29/30 spent 0.191077248193 vs the 0.20 cap. In its sixth cycle the native NREM admissions at ticks 381 and 382 captured 0.018845212646 fresh and 0.005565370433 carried respectively. The maximum fresh and carried previews were both approximately 0.01884635 at the first admission and both approximately 0.00556537 at the second. Thus the original final-slot cohort-only hypothesis was incorrect: in that trace neither within-class ranking nor borrowing had a full-allowance candidate at the last slot. Capacity-aware selection and bounded borrowing are isolated experimental controls for heterogeneous opportunity; a null result is expected when all available records share depleted physical contacts. These are historical measured values, not Wave61 acceptance targets.

Wave60 also showed distinct stored vs live residual input/score hashes during read-only recall without reliable exact-sequence rescue. Wave61 asks whether these pre-mesh differences can enter real local plasticity during training and persist when the residual is removed.

## Preregistered controls

- `replay_capacity.py`: estimate nominal current + subsequent cadence slots before earliest NREM exit and cycle end, from post-advance physical clock (integrated tick = 1 ms). No assumption about future energy, recovery or availability. Reorder positive native previews only; same cohort/lane, preserving unserved distinct-event class or same event. Keep normal order if sufficient. Strict mode does not borrow. Borrow mode can choose a fresh candidate only on the last nominal slot, when preferred carried maximum cannot fill the released allowance and a single fresh candidate can; require no debt and pre-borrow cohort imbalance <=1, post-borrow <=2. Repay on actual positive carried transfer; no stacked debt. Report any terminal debt. No extra physical ticks, tag creation, priority rewrite, future event lookups, or cap raise. Original post-cortical exact preview and prewrite mass bound remain authoritative.
- `residual_learning.py`: a sealed owner-bound bank acquired from the first two full native supervised rounds, followed by three separately restored third-round teacher arms (`residual_observe`, `residual_stored`, `residual_live`). Only actual previous-window activity and authenticated past prefix contribute to the pre-mesh cue. Same norm and Wave60 alpha/resonance gates. The active native training scope and actual output identity are checked. Snapshot real tick-resolved zonal/recurrent eligibility **before** the existing teacher update; reconcile with genuine SLL update receipt and report hashes, credit ticks and applied update norms. No invented eligibility, no target injection into cue, no direct logit or extra learning rule. Existing closure credit and physiology policies remain unchanged. Paired first intervention can isolate input/eligibility differences before histories diverge; later differences are across separate learning histories.
- Native cross-factor evaluation: 3 read-only residual probes after each training arm and after six matched awake holds (8 ticks each, no replay); passive read tests learned effect without residual actuation. From passive trained snapshot alone, compare Wave60 paced persistent vs strict capacity vs bounded borrow over six natural NREM/REM cycles of 8 ticks, same 0.20 cap and cumulative release schedule; independent from teacher-arm effect. No claim of mass-matched retention unless actual L1 agrees; no tuning on protected cases. Equal physical schedules, explicit unscored events, exact-sequence metrics, separate protected cases, exact before-image rollback.
- Two distinct native fixture seeds 19/20 and 29/30, 4 train cases in 2 families plus 6 protected held-out cases; 608 physical ticks per seed in this experiment (128 common acquisition + 192 branched teacher + 288 branched retention), evaluation ticks separately metered. CPU native CI; no heavy host training or checkpoint promotion.

## Verification

Local partial workspace: `python -m unittest discover -s tests -p 'test_wave61_capacity_residual.py' -v`: 5/5 passed; Wave60 contract regression 4/4 passed; `python -m compileall -q ziwago tools tests`: passed. The local workspace has no PyTorch/pytest; native workflows and measured JSON are required before judging outcomes. See `.github/workflows/wave61.yml`.

## Native measured results (2026-12-29)

Source commit [`53c4de1496b5ff1bd3f51afd0e505f749fd0d9e5`](https://github.com/GitMaxer/lane1beta/commit/53c4de1496b5ff1bd3f51afd0e505f749fd0d9e5); [GitHub Actions run 52362437532](https://github.com/GitMaxer/lane1beta/actions/runs/52362437532), **both jobs succeeded**. Verified ZIP SHA-256 against GitHub artifact metadata: primary `9c60854ad6dba8f1decb47f5aba947a7b52e9d917dda34507383239300a6b989` (artifact 18077918998), replication `773d87c88023c769f4a54c149edcaea18768a187593fd3fc85d49722172245e4` (artifact 18078876088). Each JSON field below is under `arms.fixed.residual_learning.experiment` unless noted. 608 actual experimental physical ticks per seed, 7776/8630 evaluation ticks (top-level `eval_executed_ticks`). Both source restores, matched retention cycles, and bank seals passed; no release permitted.

| Train seed pair | Bank recorded/32 | Bank addresses | Stored applied / scored / credited physical ticks | Live applied / scored / credited physical ticks | Passive exact after training -> after awake hold | Stored exact after training -> after awake hold | Live exact after training -> after awake hold |
|---|---:|---:|---|---|---|---|---|
| 19/20 | 31 | 16 | 12 / 12 / 24 | 12 / 12 / 24 | 3/4 -> 2/4 | 2/4 -> 3/4 | 2/4 -> 2/4 |
| 29/30 | 28 | 16 | 11 / 10 / 20 | 12 / 11 / 22 | 2/4 -> 2/4 | 1/4 -> 1/4 | 1/4 -> 2/4 |

`learning_arms.*.training.counts`, `trained.panels.residual_observe`, `awake_hold.final_residual.panels.residual_observe`. All protected exact = **0/6** at these endpoints. First intervention at position 1 in the first lesson, all preceding positions equal on both seeds; in every pair (`teacher_comparison`) input, score, eligibility and native update differ. Stored vs live both applied 12/12 primary and 11/12 replication (one stored abstention); later histories diverge. Thus residual affects real learning but **not a reproducible gain**. The first stored/live intervention and matched onset were identical in prior history within each seed; subsequent weight paths may differ. The stored training arm reduced immediate exact by 1/4 on both seeds. Mean teacher stored/live residual cosine 0.165 primary and 0.273 replication for stored arm.

| Seed | Baseline actual L1 | Strict | Borrow | Positive cycles | Distinct fresh events | Positive borrow / terminal debt |
|---|---:|---:|---:|---:|---:|---|
| 19/20 | 0.199999978766 | 0.199999978766 | 0.199999978766 | 6/6 | 3 | 0 / 0 |
| 29/30 | 0.191077248193 | 0.191077248193 | 0.191077248193 | 6/6 | 4 | 0 / 0 |

`capacity.by_branch`, `capacity_branches.*.cycles`. Every capacity policy produced the same within-seed mass and exact retention trajectory: primary 3,3,3,2,2,2 /4; replication 0,2,2,2,2,2 /4; protected 0/6 at all cycles. Replication policies: seven native-sufficient scans and one same-class-insufficient; at tick 382 both cohorts max preview 0.005565370433, remaining quota 0.014488122240. **No actual native borrowing was triggered**; pure contract tests cover eligibility and debt, not native quality. Unused 0.008922751807 L1. The pre-scan mass per record is not a unique contact budget; Wave62 will measure the union directly and test bounded early release. Same cap, actual mass equality within each seed; replication did not attain cap.

Cross-run passive regression vs Wave60: 29/30 all 48 positions matched exact input/score/prediction/receipt, all 12 lesson before/after hashes matched. For 19/20, all 48 inputs and predictions matched but only 1/48 score hashes and 0/12 paired lesson-weight hashes matched across separate CI runs. Do **not** claim bitwise cross-run determinism for primary. Within-run branches use exact rollback and matched clocks. No quality surrogate, no checkpoint promotion.

### Verbatim passive recall after awake hold

The following are JSON `response` values (quoted using JSON serialization; train keys abbreviated for legibility). No reference-dependent rescoring.


primary:

| Case | Observe | Stored | Live |
|---|---|---|---|
| protected/a | `""` | `""` | `""` |
| protected/b | `""` | `""` | `""` |
| protected/dev-48ea09fa73b… | `"Person 4."` | `"Agent 3."` | `"Agent.."` |
| protected/dev-a8106e554b6… | `"Person.."` | `"Person"` | `"."` |
| protected/reserve-15d2e72… | `"."` | `"."` | `"."` |
| protected/reserve-b2b1891… | `"Agent.."` | `"Agent.."` | `"Agent.."` |
| train/2c5cb9b1f9d380116e5… | `"Agent.."` | `"Agent.."` | `"Agent.."` |
| train/e7a9835b861d80e3276… | `"Person 2."` | `"Person 2."` | `"Person 2."` |
| train/2ec9a94d210e1cfdabd… | `"Agent.."` | `"Agent 3."` | `"Agent.."` |
| train/7ff277304bbaaf33029… | `"Person 4."` | `"Person 4."` | `"Person 4."` |


replication:

| Case | Observe | Stored | Live |
|---|---|---|---|
| protected/a | `"."` | `"."` | `"."` |
| protected/b | `"."` | `"."` | `"."` |
| protected/dev-48ea09fa73b… | `"Person."` | `"Agent."` | `"Agent.."` |
| protected/dev-a8106e554b6… | `"Person.."` | `"."` | `"Person.."` |
| protected/reserve-15d2e72… | `"Person.."` | `"."` | `"..."` |
| protected/reserve-b2b1891… | `"Agent.."` | `"Agent."` | `"Agent.."` |
| train/2c5cb9b1f9d380116e5… | `"Agent."` | `"Agent."` | `"Agent.."` |
| train/e7a9835b861d80e3276… | `"Person 2."` | `"Person"` | `"Person 2."` |
| train/2ec9a94d210e1cfdabd… | `"Agent.."` | `"Agent."` | `"Agent.."` |
| train/7ff277304bbaaf33029… | `"Person 4."` | `"Person 4."` | `"Person 4."` |

