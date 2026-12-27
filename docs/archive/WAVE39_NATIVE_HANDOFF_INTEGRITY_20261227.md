# Wave39 — freeze evaluator evidence and validate actual checkpoint authority

Base b61426432de6c59a54c5c2c787018db81c063d2b, PyTorch 2.16 CPU. No GPU, exact G3, pretraining, or live assimilation. The controlled native tests use a two-zone 32-neuron CPU Flat with real physical ticks and SLL features; fixture-only refractory=0 and strong afferents ensure actual eventful endpoint support. Scores are deterministic test-evaluator scores, not linguistic competence.

## P0: a pinned acceptance-plan digest did not freeze the actual decision

A real native staged trial had original heldout threshold 1.0, case score 0.4 throughout, and all three eventful endpoints. A callback changed only the caller's min_heldout_score to 0 mid-trial. Original code reported PASS_STAGED_GATES, x=0, full runtime state restored=True, and the original plan SHA, even though the actual plan hash had changed. This does not depend on fake clocks or corrupted weights.

The legacy trial now independently snapshots the pinned data-only plan, checks the caller pin after baseline scoring and before returning a verdict, and rejects observed drift. The newer four-arm TRACE-FIRST attribution path also uses an independently owned plan for all callbacks and rechecks the caller pin after the fully reversible arms. No callback can change the local trial budget or threshold by mutating the caller plan. The still-trusted independent evaluator owns case labels/measurements; this is not cryptographic attestation against an evaluator that fabricates receipts. Normal source/export/candidate digests are unchanged by metadata copies.

## P0/P1: historical native evidence changed retroactively through aliases

A native warmup row had actual decoder feature norm 1.0590188503, outside predeclared upper bound 1.04. Next physical tick was 1.0299559832, inside. Reusing the earlier mutable observation dictionary and rewriting its norm caused the old _validate_trace to report x=0; the actual qualifying observed endpoint was x=1. The native original state was restored in both cases. The new validation snapshots the observation rows before subsequent callbacks can overwrite them, preserving the original x=1 decision.

Raw native outputs can also alias a live tensor or a reusable dictionary. Snapshot the evaluator's data-only evidence inside the evaluation transaction, not after state rollback. Tests use actual cortical Ca state plus a reused report dictionary, checking tensor equality with the measured values and independent storage. Exported/candidate norm corridors, binding slices and common manifest fields also no longer alias each other's mutable containers or the caller plan. This copies only evaluator-provided data, not the organism state. Ordinary string outputs and scalar receipt fields preserve values and shape.

## P0: legacy knowledge-pack admission checked redundant data rather than what v19 restores

load_knowledge_pack checked outer spiking_language_state and moe_cortex_state. However, v19's full checkpoint loader explicitly discards these redundant compatibility fields and restores authoritative core_runtime_state.spiking_language_loop and core_runtime_state.moe_cortex. The outer unit projector could coexist with nonunit inner weights; outer cortical eligibility/LTD declarations could disagree with the actual inner policy.

A contract-level 16×1024 topology stand-in (no real G3 allocation) paired with a real small native CPU SLL demonstrated the old admission accepting two outer normalized columns, then permitting an authoritative SLL restore of two columns with norms [2.0, 2.0]. The actual v19 dispatcher uses precisely the nested fields tested. No claim is made of a full G3 loading test.

Admission now validates authoritative projector geometry, dtype, finite values, actual nonzero support and normalization, and authoritative cortical topology plus all 48 learning-policy declarations before restore. Separately supplied compatibility copies must also satisfy the existing checks; SLL weights and vocabulary must agree byte-exactly. Valid normal saved artifacts share the authoritative state dictionaries/tensors, bypassing duplicate checks. Tiny nonzero columns can no longer be silently classified as empty by their norm threshold; exactly zero legacy columns remain allowed. This prevents inconsistent restore admission; it does not transform the legacy full-checkpoint knowledge pack into a safe per-slot live import. The existing external trainer remains unchanged.

## Research/measurement discipline

- [NIST AI RMF 1.0, MEASURE](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf#page=33): independent, repeatable and documented evaluation is crucial to an auditable decision. Pinning the actual implemented threshold and retaining time-local measurement receipts are specific Lane1 engineering prerequisites.
- [Dwork et al., NeurIPS 2015, Generalization in Adaptive Data Analysis and Holdout Reuse](https://proceedings.neurips.cc/paper_files/paper/2015/hash/bad5f33780c42f2588878a9d07405083-Abstract.html): repeated adaptation on the same holdout can undermine statistical generalization. For future trainer comparisons, retain an independent untouched final test, predeclare endpoints/corridor and minimum practical gain, report paired uncertainty at family level, and treat repeated development probes as development rather than independent holdout evidence. This change does not implement a reusable-holdout mechanism or establish its statistical guarantees.

## Validation

- 30/30 CPU native-handoff, existing trainer-handoff, trace-acceptance and Wave13 tests passed (58.57s; 5 new actual native ownership/drift cases).
- 41/41 CPU pack/rollback tests passed (9.11s; 8 new authority contract cases).
- 71 total focused tests, 13 new. False-pass witnesses reproduced directly in pinned baseline methods. Actual valid native original state SHA restored after stage; existing valid four-arm result and manifest behavior still pass. No model quality or GPU performance claim.

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider tests/test_wave39_native_handoff.py tests/test_trainer_handoff.py tests/test_trace_acceptance.py tests/test_wave13_core.py
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider tests/test_wave39_knowledge_pack_authority.py tests/test_knowledge_pack_contract.py tests/test_wave37_native_integrity.py
```
