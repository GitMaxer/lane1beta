# CAM LVIII: exact ephemeral physical Mesh eligibility frames
**Experimental default-off, exact native parity after explicit nonphysical metadata normalization.**

At the actual physical MoE tick, seal the native paired zonal and recurrent FP32 eligibility snapshots into immutable lossless byte carriers. Use zlib level 1 on grouped float byte planes if smaller, otherwise raw bytes. Authenticate both the compressed payload and the logical source tensor SHA. Pin the carrier identity, tick, kind, shape, codec and hashes at the actual native credit stamp, reconstruct the original FP32 values at the existing `_learn_token` boundary, and verify exact logical hashes before the original native Mesh learning call. Scope is bounded, CPU-only, disposable, and mutually exclusive with the separate ternary credit experiment. No physical update rule, new tick, eligibility approximation or training target is introduced.

No dense shadow snapshot retained by the scope; it stores only weak source references, identity integers and hashes for actual consumption receipts.

## Actual matched native results
Fresh seeds317/331/337, actual 396 paired native physical snapshots (792 individual original tensor owners), all consumed and all original paired raw sources released before decoding as verified by weak references. The dense observation arm and packed actual frame arm retain exact chronological physical/query/credit receipts.

| Native seed | Paired frames | Dense narrow payload B | Packed payload B |
|---|---:|---:|---:|
|317|138|847872|634141|
|331|132|811008|616727|
|337|126|774144|586123|
|Total|396|2433024|1836991|

Narrow snapshot payload reduced 24.50% (596,033 B). Across both arms: 984 matched native learning ticks, 256 actual token updates and 1,176 matched evaluation ticks. Old/fresh conditional 31/72 and 27/66, free 2/24 and 1/24 exactly identical; no both-correct pairs. This measures only the physical eligibility snapshot payload, not full process RSS, peak transient decode allocation, speed, or global model compression. All decoded traces currently held until native Mesh learning completes; a later lazy per-tick decode can potentially reduce actual peak raw eligibility ownership further.

## Exact boundary of the parity claim
The first test correctly rejected strict full export hash equality. Recursive comparison of actual exported trees identified only eight real wall-clock `language_memory_records[i].observed_at` values and six differing process-local cache identity/version fields. The native cache stamp is `(name,id,data_ptr,shape,dtype,_version)`. For the **comparison only**, normalize record timestamps and stamp fields 1/2/5 (26 explicit paths, 14 actual differing leaves per fixture). No weight, cache key, shape/dtype, pole, trace, RNG, chemistry, episode value or other state is omitted; all actual differing leaves must be inside the explicitly enumerated paths, then the normalized complete logical state digest must match. The quiet evaluation witness likewise differs only in the raw timestamp-containing record hash; each evaluation must preserve its own original exact complete state and protected witness before/after. All other quiet physiology and protected hashes, native token outputs, actual evaluation receipts and clock counts match exactly. Independent audit validates the allowlisted paths, source/decoded identity receipts, exact state and evaluation receipts, and payload totals.

Source SHA 66b5220ae12ddd567d72067fa6d052ebf0e6e748b9d9d21af971ee3ee5253519; [raw gzip JSON](cam_phase58_native_eligibility_frames_2026-12-28.json.gz) SHA 423f8b476e42dfcbb9e469a26ce0b50434b8ada9ad41dcb148d1f67d5063c642; [independent audit](cam_phase58_native_eligibility_frames_audit_2026-12-28.json) SHA e441dec5e6a07e98add9454df1cacc7a6d88a4b5871011be75b2cf347402ca46. Unit3 passed.

## Research
- [BrainTrace: Model-agnostic linear-memory online learning in spiking neural networks, Nature Communications 2026](https://www.nature.com/articles/s41467-026-68453-w), [project repository](https://github.com/chaobrain/braintrace): motivation to reduce retained trace ownership; our snapshot compression is not their RTRL reformulation/compiler.
- [PyTorch tensor storage](https://docs.pytorch.org/docs/stable/storage.html): distinguish tensor logical bytes and actual backing storage; scope verifies actual original owners released, not process RSS.

G3_tested=false; release_permitted=false.

Local CPU contract: 3375 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
