# Round 08 — workspace receipts and unavailable FEP

Exact baseline `b8313049d89285f1c2289bab0896d6671bea8397`. CPU Torch 2.6.0; small real Flat 2×32, not G3, GPU or any learned checkpoint. No trainer, learning equation, scientific policy, main or remote modifications.

## A. Workspace owned receipts (E5/I2/C1/R0 = 13, verified candidate)

Actual `GlobalWorkspace.compete()` returned its persistent last_coherence list directly on both nonempty branches. Editing delivered coherence values mutated owner state; empty branch already safe. In real Integrated.present, GWOut stored in organism reflection, coherence 0.8878 and companion value were owner aliases; editing reflection receipt changed persistent list. This is diagnostic integrity, not evidence of physical broadcast change. The *public* `Integrated.telemetry(core)` also returned a shallow copy of workspace telemetry: appending a fake energy consumer to the returned energy_consumer_points list changed actual workspace telemetry and whole organism runtime SHA. Genuine baseline workspace energy is intentionally disconnected.

Return defensive coherence list copies and deep-copy only the nested workspace telemetry block. Existing receipt values, ownership state schema and equations unchanged. Do not claim all other unrelated Integrated telemetry fields are isolated.

New tests 5/5 candidate vs baseline 1/5; four concrete failures (signal, zero, actual reflection receipt, public telemetry) with empty return control. Prior suite: 127 passed/4 skipped/1 unchanged existing relay test failure in both checkouts. Combined candidate 132 passed/4 skipped/1 failed vs baseline 128 passed/4 skipped/5 failed, all exact pinned baseline. No performance claim.

## B. Absent error is indistinguishable from perfect error in MetaHead (E4/I4/C1/R0 = 15, offline diagnostic)

Column explicitly clears the local tree FEP measurement + availability in inference. The actual MoE mean error fields are zero for no available samples. Integrated passes their clipped sum as actual_error to MetaHead, even when **neither** FEP channel observed a target; MetaHead always appends the scalar into calibration history. It also stages next-tick replay priority derived from surprise and novelty. This is currently an ambiguity in meaning, not permission to change native chemistry or credit equations.

[Raw probe](round-08-workspace-evidence.json): 2 seeds (73,941), 3 modes, 4 real physical ticks each, same-owner exact rollback A/B against both old methods extracted by AST from pinned source. All 6/6 whole raw state SHA, receipts and outputs match between original and candidate. In both seeds:

- Frozen and credit-without-tree-learning (global and life learning enabled, `training_active=False`) all 8 active-zone channel observations per FEP axis per arm unavailable; scalar MetaHead actual_error/history = 0 on every tick.
- Genuine separate current neuron prediction residual = [1,1] at ticks2/3 despite unavailable FEP scalar. That residual is a different measurement, not an automatic substitute.
- Training=True control measures FEP in all active zones. At tick1 measured zero is genuine; tick2/3 reported somatic 1.6241/1.6245, clipped MetaHead error 1. Tick4 measured total 0.0499/0.0546 on seeds73/941 respectively.
- MetaHead confidence 0.5 and staged priority 0.4387703388929367 on all frozen/credit-without-tree-learning ticks. In creditable arms the probe supplies explicit synthetic scalar loss .25 to real record_credit after each real presentation. The applied meta priority on tick1 is 0; afterward equals preceding tick's staging. In credit-without-tree-learning, actual replay receipt therefore carries .4387703388929367 on ticks2–4 although the FEP source used in computing it is unavailable. Training controls stages diverge at measured-error ticks. This demonstrates ambiguity reaching replay priority, not an actual learned language outcome or a changed replay selection experiment.

The useful next protocol is to record per-active-zone typed error source/availability, physical tick, raw error and clipping, confidence/surprise, delayed priority source and application timestamps, separate unavailable vs genuine zero, and separate neuron residual vs tree local learning target. Compare calibration only on declared observed targets; continue to report missing coverage. Then test alternative error calibration, if any, in isolated same-anchor counterfactuals rather than silently feed a different target to MetaHead, action, chemistry or replay. No default missing-value substitution, no history rewrite, no new gate, no threshold change.

## Reproduction

`PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_nightlab_round08_workspace.py tests/test_v22_consciousness_thalamus.py tests/test_v22_meta_replay_priority.py tests/test_v22_phantom_consciousness.py tests/test_wave31_control_integrity.py`

`PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python tools/probes/nightlab_round08_workspace.py`

Only diagnostic receipts are collected, using actual source flags for currently active zones. No changes to the earlier G3 acceptance criteria.
