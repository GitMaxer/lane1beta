# CAM LXXII: exact support-sparse native Mesh arithmetic

**Bit-exact experimental negative performance result; default off.**

At each actual native time-resolved Mesh credit tick, compute exact support S={edge | eligibility ≠ 0 AND gathered population credit ≠ 0}. Apply native FP32 scalar/eligibility/credit multiplication and the same sequential add_(..., alpha=1/denominator) only to the indexed support; skip only provably zero products. Existing edge masks, nonstructural veto, clamp, row normalisation and native telemetry are unchanged. Strict bounded finite CPU input validation includes skipped edges; NaN with zero credit still rejects. Scope forbids overlapping packed/ternary scopes and requires actual training and chemistry tick identity. Each actual raw proposal and applied native matrix digest is compared against the dense observed arm, with direct same-file native plain arm as additional control. No output approximation or sparse structural mutation.

## Actual fresh 571/577 small native, 587 actual 4×256 native

Three modes plain, observe dense with same support/receipt instrumentation, sparse with exact indexed arithmetic. Sequential isolated CPU probe; order rotated by seed. The same source/runtime snapshot and physical replay plan per fixture. 370 actual training ticks and 111 native Mesh writes per arm, 659 actual evaluation ticks per arm (1,110 training, 333 writes, 1,977 evaluation across all arms). Observe and sparse each cover 270 actual credit ticks and **586,752 eligible edge slots**, of which 345,993 have nonzero support: **41.03% zero products omitted**. Exact raw proposed delta hashes, final zonal/recurrent W hashes, physical/query/credit receipts, complete normalized runtime SHA and native results match. Normalization only the explicitly declared wall record and process-local cache identity/version fields; exact raw evaluation restored.

| Seed / geometry | Actual calls | Support edges / all | Plain actual Mesh.learn wall | Dense observed wall | Sparse wall |
|---|---:|---:|---:|---:|---:|
|571 small|46|103315/184320|15.61ms|41.57ms|53.32ms|
|577 small|41|85496/156672|14.12ms|38.65ms|45.81ms|
|587 larger|24|157182/245760|9.42ms|24.67ms|29.75ms|
|Total|111|345993/586752|39.15ms|104.89ms|128.88ms|

Measured entire actual native Mesh.learn via temporary class method stopwatch with preserved actual owner, not estimated FLOPs. Both instrumented arms count and validate the same nonzero support; sparse is **22.86% slower** than same-instrumentation dense observe and **3.29×** plain across these fixtures. This includes exact source attestation/accounting; no optimization claim even with 41% zero products. Current dense vectorized PyTorch arithmetic is preferable here; support masks, gather/scatter and validation overhead outweigh skipped multiplications. Do not enable by default. A lower-level fused sparse kernel could have a different trade-off, but no GPU benchmark or hardware claim made.

Source SHA 65e699b3c5b5488a30780270a2e3d21267f6d5176b7c07eca568abd37d0b774c; [raw gzip JSON](cam_phase72_native_sparse_mesh_2026-12-28.json.gz) SHA 5ab1bd06825b9894cdcb2f06aaf9c36ed14ca12f324eaccbd4a718e5209a4fda; [independent audit](cam_phase72_native_sparse_mesh_audit_2026-12-28.json) SHA 7ff92beda9c26069dd994e58202549df84305587965058e3fad6032234859392.

Research motivation: [event-driven eligibility propagation](https://arxiv.org/abs/2511.21674), [BrainTrace](https://www.nature.com/articles/s41467-026-68453-w), [TESS](https://arxiv.org/abs/2502.01837). These methods change or compile learning mechanisms; this experiment only changes the exact arithmetic support inside the existing native local update.

## Regression gates

Focused 2 passed. CPU contract + CAM: 3,407 passed, 8 skipped, 15 subtests passed (406.52 seconds); NightLab/native generation: 1,007 passed (80.70 seconds). Separate selections, not additive.

G3_tested=false; release_permitted=false.
