# Round 14 — exact single-module manifest and physical storage ownership

Baseline `dc442fcebc97d23aa29ef7a722ead54165440213`. Actual tiny native Flat CPU, PyTorch 2.6.0+cpu. Stage-only; no live deployment, physics laws, official trainer, checkpoint, main or GPU changes. E5/I5/C1/R1 = 17.

## A. Pinned module declaration versus actual receiver and independent plan

A candidate's own recomputed digest does not establish that duplicated metadata came from its independent acceptance plan or the actual receiver. Existing `verify_original` verified full runtime, role operator, tokenizer, module constraints, weight tensors and sources, but not the advertised topology/binding coordinates. Existing `run_staged_trial` checked the plan SHA, but did not check that exported fit IDs/norm corridor copies actually equalled that plan.

Four separately rehashed exports constructed from a genuine native decoder slot were tested using the actual staging API, not just a stand-in. The original source SHA, original runtime pin, module tensor SHA and independently frozen plan SHA were otherwise unchanged. Each matching candidate was re-created by the native candidate builder.

| Inconsistent export | Prior actual stage trial | Candidate |
|---|---|---|
| column count 999 instead of actual 2 | PASS_STAGED_GATES, x=0 | rejected before probe/write |
| binding slice [0,2] rather than original | PASS_STAGED_GATES, x=0 | rejected before probe/write |
| fit list replaced with heldout-0; candidate reports that heldout training ID | PASS_STAGED_GATES, x=0 | rejected before probe/write |
| exported zone-rate corridor max changed independently of the frozen plan | PASS_STAGED_GATES, x=0 | rejected before probe/write |

Prior each executed 12 actual physical case probes and changed projector tensor version by +2 through install/restore. Candidate each executes zero case probes, zero version change and exact original full runtime SHA. Fixture acceptance score is the existing controlled protocol test score (not evidence of language quality). These demonstrate artifact inconsistency even without malicious intent: recomputation of integrity hashes cannot attest provenance. The sidecar fields in an external candidate need not have been obtained from a legitimate training run, and the independent plan now checks them before any case probe or assignment. It still cannot verify that an external trainer actually used only declared examples; that requires independently auditable training provenance.

A minimal change derives receiver topology/binding from one shared helper at export and preflight, compares fit/corridor duplicates by typed digest with the independently frozen plan, and compares common candidate/manifest metadata with typed digests rather than Python numeric-equality shortcuts. Stage-only `stage_module` does not possess the independent plan and therefore makes no fit/heldout validation claim; the actual trial owns that gate.

## B. Physical storage independence, not just Python identity

Actual tiny Cortex `w_fb` and `w_rec` each have [32,32] slow-weight tensors. Controlled views of the same backing allocation (zeros obey original masks/bounds) demonstrate:

| Owner layout | Prior single-module import | Version delta previous / new |
|---|---|---:|
| independent allocations, unchanged payload | staged, exact SHA | +2 / 0 |
| distinct contiguous tensor objects, offset 512 of 1024 elements overlap | exported; stage detects mismatch only after writes then restores exact logical SHA | +4 / 0, reject pre-export |
| contiguous views offset 1024 of 1024, fully disjoint in same allocation | staged, exact SHA | +4 / 0 |

For overlap, modifying one explicitly writable w_fb contact in the shared region while leaving w_rec unchanged makes materialized bytes disagree with the independently checked payload. Previous rejection occurred after touching storage, not during admission. A receiver can even switch from independent to overlapping equal-zero backing views after an export: full logical tensor SHA remains identical, so logical digest alone cannot prove independent assignment coordinates. A new native test confirms this is now rejected before writes.

The reusable `_require_disjoint_owner_storage(owners)` receives an actual mapping of owner tensors. It checks metadata-only storage spans by real address, device, stride, shape and element size, rejecting internal overlap or unproven internal geometry. Intersecting contiguous spans are a concrete physical overlap even if tensor identities differ. Distinct nonintersecting spans are legal even in one backing allocation, including disjoint transposed views. Intersecting noncontiguous hulls or uncertain internal overlap are conservatively rejected as unproven, not asserted to overlap at each address. No copies, tensor data scans, synchronization or allocation-scale traversal inside this helper; no CUDA execution evidence. Single-module export and preflight invoke it. This scope validates the supplied trainable owners; it is not a general alias census of every hidden temporary or all possible external storage views.

Installation and rollback now skip only bit-identical tensor copies, using the existing raw-byte equality comparator (including signed zero), not numerical equality. A changed owner still takes the existing write; a body that legitimately restores an owner to its original bytes needs no redundant restore write. The full before/after digest checks remain. No throughput gain asserted: stage-time exact comparisons have a cost, and physical inference is unchanged.

## Independent same-owner control

The probe loads the exact prior source from the pinned Git object in a temporary namespace and runs both methods against the identical disposable native owner and same current source fingerprint. This is a controlled method A/B, not a comparison of differing code-identity hashes. Valid native actual raw logits, token choices, physical tick receipts, baseline and candidate endpoint reports, stage SHA and gate outputs match exactly after excluding only measured wall-clock fields:

`516e77379c5b007de92906467157bd66fc27f44a5878d96b89961c0e40954bb7`

This valid actual-probe test uses arbitrary tiny vocabulary target IDs and does not establish useful learning or acceptance of a G3 candidate. All tested prior/candidate paths restore the original complete runtime SHA. No existing digest has been weakened; both admission and stage-only status remain explicit.

## Reproduction

```sh
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round14_module_handoff.py
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_14_module_handoff.py tests/test_trainer_handoff.py tests/test_wave29_handoff_evidence.py tests/test_wave39_native_handoff.py tests/test_audit_integrity_regressions.py
```

Actual targeted regression: **55 passed**, including 11 new tests, one unrelated pytest deprecation warning, 26.60 s. Full actual results in [evidence](round-14-module-handoff-evidence.json). No real G3 or T4 trial, no trainer authorization or online-continuation claim. Further work should bind training provenance and exact supported module coordinate manifests independently, then validate real native continuation/retention with immutable evidence.

## Root additional boundary experiment (unresolved, no runtime change)

The new single-module helper checks owner spans **inside the selected slot**.
Root separately tested controlled overlapping FF views across cortex/0 and
cortex/1 (different Tensor objects, equal backing storage). The complete
same-owner single-module export still accepts the chosen cortex/0, then
the actual staged candidate changes one writable contact 2→0, consequently
also changing the unrelated zone's logical bytes. Current full non-module
digest gate rejects before yielding the stage:

`Staged install changed non-module runtime state or candidate bytes`

Whole exact original runtime SHA recovered; actual shared version count
nevertheless +2 (write/restore). [Raw witness](round-14-single-cross-slot-gap.json).
This is a demonstrated **rejected** stage with late admission, not an
accepted bypass or live release. V2 full native bundle now checks all
trainable owner storage spans and rejects the same kind of overlap before
writes. Single-module preflight could be expanded to all relevant known
owner coordinates, without cloning whole constraints or claiming a
complete census of every hidden temporary. Defer to R16 adversarial
integration with disjoint same-storage and ordinary native parity
controls; no second runtime edit after R14 combined gate started.
Reproduce `PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round14_single_cross_slot_gap.py`.
E5 I4 C3 R0 = **15**, verified diagnostic.
