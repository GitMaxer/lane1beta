# Round 14 — typed binding dependency evidence and partial-inventory boundary

Exact baseline dc442fcebc97d23aa29ef7a722ead54165440213. CPU PyTorch2.6.0. Scope the read-only v1 `slot_binding` diagnostic and shared tensor fingerprint used by Mesh/CA3; no change to strict native v2 whole-owner, payload, source, role or slot-reintegration checks. No new adapter, schema/version migration, live installation, training launch, checkpoint or GPU.

## Reproduced defects

The baseline `compare_binding_dependencies` compares values using equality without first checking that either is a fingerprint. Two receipts with the same None, empty dict, fake SHA, malformed shape/rank or inappropriate address dtype can therefore return coordinate_compatible=true. It ignores a contradictory explicit `unknown` entry. Identical nonempty tokenizer strings that are not a SHA-256 are accepted. Capture also records floating-point sparse anatomical indices, impossible recurrent destinations or invalid lag address values, and complex tensors can evade the floating-only finiteness check. Quantized tensors throw an unsupported representation error rather than clear admission failure. A structurally valid but syntactically forged matching digest cannot be cryptographically authenticated by this diagnostic alone; v2 exact source verification remains mandatory.

Actual tests attach a real CompositionalVSABPEEncoder (3 base tokens, eight 256-bin modules, actual 64-D projection, temporary synthetic tokenizer files) to the genuine tiny Flat fixture with actual native 2×32 Cortex, Mesh and lag router. Controlled invalid raw fields: fractional zone targets, out-of-range recurrent target, bad projection width, non-uint8 base bins, zero off-diagonal delay, nonfinite complex projection, fake tokenizer ID. Baseline capture has no sufficient unknown status; candidate classifies each as unknown and comparison fails closed. Each bad-field capture preserves complete raw owner SHA, no tick/learning/state mutation.

## Boundary change

- Canonical full fingerprints require shape list of positive Python integers, correct path-specific rank and native dtype, exactly 64 lowercase hexadecimal SHA and no absent/malformed object. Cross-check dimensions among module geometry, base bins, VSA projection, zone/recurrent maps, router and theta, square lag matrix; known geometry bounds. Capture checks actual integer address ranges and lag diagonal/off-diagonal documented owner ring constraints. Invalid known coordinates and contradictory unknown flags are unverified, never a compatibility pass. Identical malformed containers also fail closed.
- The generic `fingerprint_tensor` remains usable for any finite real dense nonquantized numerical tensor (including integer/boolean, scalar, reduced precision, strided). No path-specific rank/shape/dtype restrictions in this shared primitive. Reject complex and quantized representations explicitly; logical lazy negative views resolve before hashing to match their materialized real values. Ordinary geometry framing and SHA bytes unchanged.
- Historical test fixture with literal tokenizer string and impossible fake ranks updated to use a real-format digest and coherent tiny coordinate shapes, not a relaxation of admission.
- No new claim of digest origin. The comparison remains a partial compatibility observation, and `whole_organism_parity_proven` remains False on every return.

## Verification

- Initial exact baseline: **19 failed, 4 passed** in binding/adverse suite. First candidate related gate 44 passed in21.63s.
- Expanded six-file gate including shared Mesh BPTT, CA3, native trainer handoff and external slot tests: **65 passed in17.66s** prior to final logical-negative-view extension. Final narrower binding/CA3/Mesh gate **54 passed in5.73s**. Final dedicated including the explicit scope boundary test **30 passed in4.69s**.
- Valid actual same-owner receipt unchanged before/candidate byte-for-byte; raw owner SHA `507de9bc938cf2fa2de892aa8c2acede47ab28916d27951fdf6b7ee6d8dd7d33`, known dependency receipt digest `f5beda0c311e551322c4a2d7f0cf43b8dbeb8eec78637c9a934bc95344a1225f`, full parity JSON SHA `fd3b1a50d3fad158abe427a56da6f36642da090c5e54d67eee4603f7854dd2c1`. Repeated capture and compare are state neutral. Legitimate dynamic-router differences remain separated from coordinate mismatches.

Commands:
```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=tests:. /tmp/nightlab-cpu/bin/python tests/test_night14_binding_integrity.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=tests:. /tmp/nightlab-cpu/bin/python tests/test_night14_binding_integrity.py --composition-gap
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /tmp/nightlab-cpu/bin/python -m pytest -q tests/test_night14_binding_integrity.py tests/test_slot_binding_dependencies.py tests/test_mesh_bptt.py tests/test_ca3_batch.py tests/test_trainer_handoff.py tests/test_external_slot_weights.py --tb=short
```

Priority E5 I3 C2 R1 = **12** (2E+2I−C−2R). Strong evidence of a malformed-diagnostic acceptance defect and shared fingerprint failure; existing strict v2 anchor is separate, no discovered bypass of that source contract.

## Deferred completeness gap: actual BPE runtime composition

Controlled real VSA fixture, token3 ("ab"). Changing only runtime BPE tree children from (0,1) to (1,0) changes actual cortical projection L2 **8.398252487**; complete runtime SHA changes, whereas the known v1 binding receipt remains byte-identical and comparison still says coordinate_compatible=true; whole_organism_parity_proven=false. This is a source-based proof of the v1 partial-inventory limitation, not an actual installed slot or accepted v2 handoff. Adjacent gap JSON contains native projection hashes, full runtime before/after hashes and actual comparison receipt.

If this v1 diagnostic becomes an independent compatibility gate rather than a partial report, a new versioned inventory should explicitly pin runtime BPE children, composition/hash metadata (hash keys/window/module offsets) and relevant native geometry. Do not silently add mandatory fields to the historical v1 schema or declare equivalent full systems from equal partial receipts. Existing exact v2 raw runtime/source/tokenizer checks remain the authoritative admission mechanism. E5 I3 C3 R2 = **9**, defer separate schema work.
