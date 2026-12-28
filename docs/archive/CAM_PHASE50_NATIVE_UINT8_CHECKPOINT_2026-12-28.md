# CAM L: exact UINT8 episode checkpoint carrier
**Default off, no quantization of any learned values.**

Phase XXXI encoded authoritative native episode records in lossless frames, but putting opaque Python bytes into the outer PyTorch serialization caused unnecessary pickle expansion. Phase XLI demonstrated a UINT8 carrier for SLL historical events. This phase extends that storage mechanism to native full-checkpoint hippocampal episodes, preserving the original bytes frame envelope and ordinary default.

The explicit `save_self_contained_checkpoint(..., episode_frames=True, episode_frame_storage="uint8")` stores the same concatenated frame bytes in one native CPU contiguous uint8 tensor plus exact per-frame lengths; no lossy conversion of source tensors. Exact logical checkpoint SHA and episode digest are unchanged. Loader requires the existing explicit allow_episode_frames flag and correct independently supplied archive SHA, weights_only loading, rejects mmap for these envelopes, validates dtype, storage extent, offset, geometry, bounded lengths and internal digest, and passes reconstructed canonical payload to the ordinary validation/restore path. Legacy bytes frames remain readable. The ordinary save/load defaults are unchanged.

## Measurements
Fresh seeds 181, 191, 193 × actual terminal store loads 8 and 32. 120 actual terminal episode records; three fully serialized and loaded native file types per fixture, 864 matched real Life ticks, 360 actual graph reads, 18 native isolated SWR calls (not physiology bouts). Every normalized full runtime digest and all native physical, graph, apical and sequence receipts match across all three carriers. Every actual legacy compressed frame byte and length matches uint8. 54 invalid native load attempts rejected before owner mutation (9 per fixture: missing opt-in, absent/wrong SHA, mmap, corrupt logical digest, corrupt frame content, wrong length, dtype, extra underlying storage).

| Actual native episodes/fixture | Dense full bytes (3 files) | Legacy frames bytes | UINT8 frames bytes | UINT8 vs dense | UINT8 vs legacy |
|---:|---:|---:|---:|---:|---:|
|8|19,719,397|19,620,325|19,600,582|−0.6025%|−0.1006%|
|32|21,961,751|21,563,105|21,487,932|−2.1575%|−0.3486%|

Across the six full files the new carrier saves an additional **94,916 actual bytes** versus legacy frame envelopes. The scope is a small synthetic native checkpoint fixture; do not infer savings for full G3 or larger actual production states. Non-episode weights dominate these full files. Transient encode/decode copy costs are neither claimed zero nor benchmarked as RSS improvements.

Source SHA 590e044d382a318ea71f36f982e789febb07d883f451f152ed450f3d2af899c5; [raw gzip JSON](cam_phase50_native_uint8_checkpoint_2026-12-28.json.gz) SHA 44bd42f2e2eb70e466da59f898a0a3997e0d2ba18b4b311c96e153880a1141a0; [audit](cam_phase50_native_uint8_checkpoint_audit_2026-12-28.json) SHA d071c0d4ee2148c9fdcf9cd0b8c14a2c5b9a8b9c9e6f6ae02edae6f33ebf1e42. Unit and integration: 22 passed, including original frame format tests.

## Research
- [PyTorch 2.16 serialization semantics](https://docs.pytorch.org/docs/2.16/notes/serialization.html) and [torch.save](https://docs.pytorch.org/docs/2.16/generated/torch.save.html) describe separately serialized storages and default protocol-2 pickle. The exact measured carrier optimization changes the outer format, not episode data.
- [Lossless Tensor Compression as Program Synthesis / Brevis](https://arxiv.org/abs/2608.02162); [ULPack reference-conditioned compression](https://arxiv.org/abs/2610.14184); [LLM incremental snapshot compression](https://arxiv.org/abs/2505.09810) motivate separate future trajectory compression. No external algorithm's claimed reduction is transferred to this system.

G3_tested=false; release_permitted=false.

Local CPU contract: 3333 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
