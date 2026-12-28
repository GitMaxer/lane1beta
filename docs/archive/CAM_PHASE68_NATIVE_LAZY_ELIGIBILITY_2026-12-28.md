# CAM LXVIII: exact lazy reconstruction of physical Mesh eligibility

**Experimental, default-off, bit-exact narrow decoded-tensor lifetime improvement.** Extends the earlier LVIII authenticated lossless physical eligibility carrier; does not change eligibility trace mathematics or native learning arithmetic.

## Native mechanism

Previously every paired immutable packed trace in each native token's dwell was eagerly expanded during SpikingLanguageLoop._learn_token; the lists retained all decoded FP32 traces until Mesh.learn. The new explicitly nested CPU-only packed-frame scope authenticates the original physical carrier identity and tick at the existing boundary, records authorization, and defers exact reconstruction to the real SynapticMesh.learn per-tick loop. Both zonal/recurrent tensors are authenticated against the original physical source digest, same chemistry tick and one-use carrier identity before their native accumulation; the actual DA/NMDA and FP32 multiply/add/denominator order is unchanged. Release those decoded local tensors immediately after that tick's contribution. No approximation, thresholding, new clock, or fabricated source. Eager and lazy use identical packed encoding and independent raw source digests.

Some authorized trace pairs do not reach Mesh.learn because the native token has no qualifying winner/learning event. These are explicitly counted as authorized but not decoded; an unused payload does not receive a pretend decoder receipt. Used traces must pass exact reconstruction, fail closed for absent scope, wrong tick, duplicate or wrong identity, and release all decoded owners at exit. Scope rejects overlap with the experimental ternary pathway.

## Actual fresh 487/491/499

| Measured quantity | Eager packed | Lazy packed |
|---|---:|---:|
| Actual captured physical paired snapshots |372|372|
| Authorized pairs |372|372|
| Actually decoded pairs |372|328|
| Authorized but unused (not decoded) |0|44|
| Peak simultaneous raw decoded tensors (every fixture) |8|2|
| Peak raw decoded tensor storage bytes (every fixture) |24,576|6,144|
| Raw decoded bytes still live at exit |0|0|
| Actual training ticks per arm |468|468|
| Native token updates per arm |126|126|
| Actual evaluation ticks per arm |591|591|
| Old conditional correct /72, eventful /72 |23, 56|23, 56|
| Fresh conditional correct /66, eventful /66 |22, 52|22, 52|

A **75% reduction in peak concurrently live reconstructed FP32 trace storage**, 11.83% fewer actual decode pairs (44/372). This is measured by weak references to live decoded tensor owners and their actual storage size, not an estimate from file size. There are also 936 matched actual training ticks and 1,182 matched evaluation ticks across the two arms. Original captured raw eligibility payload across fixtures 2,285,568 bytes; both arms use the same packed carrier, so this phase measures temporary decode lifetime, not incremental stored payload savings over LVIII. It does not claim whole-process RSS/VRAM, decode allocator transient bytes, speed, or G3 performance.

Independent actual receipt audit confirms exact physical/query/native-credit receipts, identical logical and carrier source hashes per real tick, exact evaluation results and protected owners, complete normalized exported runtime SHA equality. Across each fixture only 14 actual leaf differences (wall observed_at and process-local apical-cache identity/version), among 26 explicitly declared normalization paths; no tensor or RNG values omitted. Quiet-state comparison differs only in the hash of wall-clock observed-language records; each evaluation restores its own exact raw anchor. No change to native default semantics was intended.

Source SHA 1d59533526f5585c65fb2c8129922aa2b6b4e4c938fff4efef76e3c09aa811d0; [raw gzip JSON](cam_phase68_native_lazy_eligibility_2026-12-28.json.gz) SHA 22d695b39871236c72738c855072b1321c05267df284e5c768501004b404394c; [independent audit](cam_phase68_native_lazy_eligibility_audit_2026-12-28.json) SHA 70eb0c68191bc3fa16afc94f1ea6735035090e6cc5e5b84cf1889930700e95f6.

## Research context

[BrainTrace linear-memory online SNN learning](https://www.nature.com/articles/s41467-026-68453-w), [Traces Propagation](https://arxiv.org/abs/2509.13053), [event-driven eligibility propagation](https://arxiv.org/abs/2511.21674), [TESS](https://arxiv.org/abs/2502.01837). These investigate ways to limit SNN learning memory and compute; our change is an exact lifetime optimization within the existing native local credit path, not their algorithms or an RTRL reformulation.

## Regression gates

Focused 5 passed (including earlier exact carrier tests). CPU contract + CAM: 3,401 passed, 8 skipped, 15 subtests passed (381.37 seconds); NightLab/native generation: 1,007 passed (80.89 seconds). Separate selections, not additive.

G3_tested=false; release_permitted=false.
