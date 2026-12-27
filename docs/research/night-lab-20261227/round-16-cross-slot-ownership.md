# Round 16 — single-module cross-slot owner admission

Baseline: `0c79da9d3798c06abfe514c7b555b0cef2665e96`. Tiny real native CPU organism 3×128, seed 19. No physical training, G3, GPU or installation to living original. This closes the boundary demonstrated in Round 14, not a bypass of the prior final digest.

## Actual independent A/B

Two distinct equal-valued native slow FF owners in cortex/0 and cortex/1 are arranged as separate allocations, disjoint contiguous views of shared backing storage, or overlapping views. A real valid candidate changes one mutable slow contact. Both implementations use the same runtime source fingerprint for this method A/B and the same paused owner:

| Layout | Prior export / stage / owner version delta | New export / stage / version delta |
|---|---|---|
| Separate | yes / yes / +2 | yes / yes / +2 |
| Disjoint shared allocation | yes / yes / +2 | yes / yes / +2 |
| Overlap | yes / rejected before yield / +2 | rejected before export / no stage / 0 |

All six paths restored identical complete state SHA `819298f9a1285bb9f4e48877c622937339d4b9b631105534ce5ac447e5134936`. Both valid arms emit exactly the same staged SHA and non-module SHA; [raw evidence](round-16-cross-slot-ownership.json). In a second regression, a valid exported original is changed to overlapping separate tensor views with **identical logical bytes** and no digest drift. The new verify_original and stage admission reject before writing (version unchanged). Prior verify_original accepted the receiver.

The new metadata inventory enumerates registered slow FF, FB, REC owners, two Mesh owners and SLL projector directly; it does not clone other module constraints. Use prior storage-span validator across this inventory. It permits proven disjoint spans of shared allocation and fails closed on intersecting spans or unknown internal overlap. This protects all currently registered trainable coordinates only, not a census of other runtime tensors or external clients. A reduced protocol stand-in without cortical owners remains supported. Full runtime digest and non-module guard are unchanged. No throughput/learning claim.

Baseline 2 failed / 2 passed (new tests). Candidate combined existing targeted 24 passed (35.25s; unrelated deprecation warning). Reproduce:
```sh
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round16_cross_slot_ownership.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_16_cross_slot_ownership.py tests/test_trainer_handoff.py tests/test_nightlab_14_module_handoff.py
```

E5 I4 C1 R1 = **15**; verified preflight candidate pending combined integration. No new trainer, no modification of live weights.
