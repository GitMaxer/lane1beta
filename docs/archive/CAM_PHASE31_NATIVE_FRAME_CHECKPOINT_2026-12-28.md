# CAM Phase XXXI — Actual opt-in self-contained checkpoint frame round-trip

Research only, parent f153e4fa03e967972d624c6b5c2a46ef74ad9212. Integrates Phase XXX format into actual native checkpoint save/restore, not just a sidecar comparison. Ordinary native checkpoint format unchanged by default.

## Motivation and scope

[Hugging Face Safetensors](https://huggingface.co/docs/safetensors/index) demonstrates typed tensor storage without arbitrary object reconstruction. [NVIDIA nvCOMP 2026](https://developer.nvidia.com/blog/cut-checkpoint-costs-with-about-30-lines-of-python-and-nvidia-nvcomp/) shows whole-checkpoint benefit varies by component entropy, hence measure the entire native file here, not only episodic bytes. [Brevis](https://arxiv.org/abs/2608.02162), [ULPack](https://arxiv.org/abs/2610.14184) and [NeuralZip](https://arxiv.org/abs/2610.09916) are recent lossless compression preprints, potential later tensor-wide methods. Here only the authoritative episode snapshot rows are compressed.

## Mechanism

- Native entry point `save_self_contained_checkpoint(path, episode_frames=True)` builds and validates the ordinary native checkpoint, then encodes exactly the canonical exported episode-bank path inside runtime state. No live owner mutations except usual native checkpoint path metadata. Reject unsupported aliasing, shared tensor storage, noncontiguous storage, duplicated mutable containers, empty/oversized banks and fp16 mode. Only independent contiguous native CPU episode fields, exact native data digest.
- The versioned research envelope owns compressed frames plus the remaining otherwise ordinary native payload, with the episode slot replaced by a single explicit sentinel. Original checkpoint logical SHA256 and original exported episode-tree SHA256 verified after decode. No duplicate dense episode bank in the envelope. Ordinary native save's atomic temp-file replace retained.
- Native `load_self_contained_checkpoint(path, allow_episode_frames=True, trusted_sha256=...)` requires a separately pinned SHA256 for the entire exact file before reading, strict transactional file restore, no mmap/adoption, no preloaded alternate payload or VSA override. Reject unsupported format, missing or wrong trusted digest, duplicate authoritative bank and mismatched decoded digest. Then **unchanged canonical native checkpoint validation and transactional restore** operate on exact reconstructed ordinary payload. Default load rejects research envelope; default normal save/load unchanged.
- The episode frame bytes are a bounded non-executable typed format. The **whole existing checkpoint container remains PyTorch weights-only** serialization; no claim that this is standalone Safetensors, safe loading of arbitrary uncertain input, or stronger untested production security.

## Actual evaluation

Six native fixtures: three independently seeded 8-episode and 32-episode trained native owners, 120 actual terminal stores. Actual ordinary and research native save to files, actual independent archive SHA, exact logical data digest of complete reconstructed on-disk checkpoint, actual native canonical validation, normalized live Runtime state digest (exclude only different checkpoint pathname), same native graph/physical Life ticks and isolated native SWR apical and sequence updates. All matched outputs and native state digests exact.

| Group (3 owners each) | Actual entire normal checkpoint file bytes | Actual research file bytes | Whole-file saving |
|---|---:|---:|---:|
| 8 episodes each |19,713,331|19,614,131|0.5032%|
| 32 episodes each |21,970,776|21,571,711|1.8163%|
| Total |41,684,107|41,185,842|1.1953%|

Actual 177,869 compressed episode frame bytes across six files. The full model checkpoint contains many other data, so the overall reduction is **much smaller** than the 76.3% resident episode data-tree reduction of XXX. This is measured storage, not whole process RAM or performance acceleration. 576 actual physical Life ticks across 2 restore arms, 240 actual graph reads, 12 actual isolated native SWR calls (not physical sleep), 112 actual apical updates and 30 actual proven CA3 transition writes across both arms. Every matched pair exact. 30 attempted invalid admissions (five per owner: no opt-in, no SHA, wrong SHA, mmap, tampered logical bank digest with recomputed whole-file SHA) rejected before native owner mutation. Tiny CPU fixtures only; no G3, GPU, actual live production run, cross-platform or throughput proof. No broad claim of semantic retention from exact bit preservation.

## Artifacts

- `cam_phase31_frame_checkpoint_2026-12-28.json.gz`: raw trace SHA256 `7db6a49e74e88473c87b00b02d985e898ab9944b2c3f10873450a259b3350c54`.
- `cam_phase31_frame_checkpoint_audit_2026-12-28.json`: independent audit SHA256 `9996deb998024f568b00640021069d27cc033c6bdce9d7dcdbf4647d4251376c`.
- Runtime source SHA256 `2aa2661dafaec97145cdcaf2730f5ef41ed82ce3ece81cb40c4c492b20dae4bd`.
- Reproduce `python -m tools.probes.cam_native_phase31 --out /tmp/phase31.json`; `python -m tools.probes.cam_phase31_audit --input /tmp/phase31.json --out /tmp/phase31audit.json`.

## Regression gates
- CPU contracts + all CAM tests: **3282 passed**, 8 skipped, 15 subtests passed (309.57 s).
- NightLab/native generation: **1007 passed** (82.43 s).
