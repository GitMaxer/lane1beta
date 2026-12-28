# Wave61 — Capacity-Aware Replay & Residual Eligibility Learning

Research / diagnostic only; not a release gate or an automatic policy selection. No master/checkpoint change. Source: Wave60 report and `fd765436cb57e06d7742ef5dcb36dcd73c5d48dd`.

## Motivation

Wave60 replicated paced replay across both independent seeds, but seed 29/30 spent 0.191077248193 vs the 0.20 cap. In its sixth cycle the native NREM admissions at ticks 381 and 382 captured 0.018845212646 fresh and 0.005565370433 carried respectively. The second admission's maximum carried positive preview was approximately 0.00556537, while fresh alternatives were about 0.0188. Moving only within carried could not fill that allowance. These are historical measured values, not Wave61 acceptance targets.

Wave60 also showed distinct stored vs live residual input/score hashes during read-only recall without reliable exact-sequence rescue. Wave61 asks whether these pre-mesh differences can enter real local plasticity during training and persist when the residual is removed.

## Preregistered controls

- `replay_capacity.py`: estimate nominal current + subsequent cadence slots before earliest NREM exit and cycle end, from post-advance physical clock (integrated tick = 1 ms). No assumption about future energy, recovery or availability. Reorder positive native previews only; same cohort/lane, preserving unserved distinct-event class or same event. Keep normal order if sufficient. Strict mode does not borrow. Borrow mode can choose a fresh candidate only on the last nominal slot, when preferred carried maximum cannot fill the released allowance and a single fresh candidate can; require no debt and pre-borrow cohort imbalance <=1, post-borrow <=2. Repay on actual positive carried transfer; no stacked debt. Report any terminal debt. No extra physical ticks, tag creation, priority rewrite, future event lookups, or cap raise. Original post-cortical exact preview and prewrite mass bound remain authoritative.
- `residual_learning.py`: a sealed owner-bound bank acquired from the first two full native supervised rounds, followed by three separately restored third-round teacher arms (`residual_observe`, `residual_stored`, `residual_live`). Only actual previous-window activity and authenticated past prefix contribute to the pre-mesh cue. Same norm and Wave60 alpha/resonance gates. The active native training scope and actual output identity are checked. Snapshot real tick-resolved zonal/recurrent eligibility **before** the existing teacher update; reconcile with genuine SLL update receipt and report hashes, credit ticks and applied update norms. No invented eligibility, no target injection into cue, no direct logit or extra learning rule. Existing closure credit and physiology policies remain unchanged. Paired first intervention can isolate input/eligibility differences before histories diverge; later differences are across separate learning histories.
- Native cross-factor evaluation: 3 read-only residual probes after each training arm and after six matched awake holds (8 ticks each, no replay); passive read tests learned effect without residual actuation. From passive trained snapshot alone, compare Wave60 paced persistent vs strict capacity vs bounded borrow over six natural NREM/REM cycles of 8 ticks, same 0.20 cap and cumulative release schedule; independent from teacher-arm effect. No claim of mass-matched retention unless actual L1 agrees; no tuning on protected cases. Equal physical schedules, explicit unscored events, exact-sequence metrics, separate protected cases, exact before-image rollback.
- Two distinct native fixture seeds 19/20 and 29/30, 4 train cases in 2 families plus 6 protected held-out cases; 608 physical ticks per seed in this experiment (128 common acquisition + 192 branched teacher + 288 branched retention), evaluation ticks separately metered. CPU native CI; no heavy host training or checkpoint promotion.

## Verification

Local partial workspace: `python -m unittest discover -s tests -p 'test_wave61_capacity_residual.py' -v`: 5/5 passed; `python -m compileall -q ziwago tools tests`: passed. The local workspace has no PyTorch/pytest; native workflows and measured JSON are required before judging outcomes. See `.github/workflows/wave61.yml`.

Native CI pending at time of initial source publication. No performance result is asserted here.
