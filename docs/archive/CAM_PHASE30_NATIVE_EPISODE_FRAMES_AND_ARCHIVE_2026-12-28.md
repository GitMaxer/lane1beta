# CAM Phase XXX — Bounded native episode frames and exact portable archives

Research only, parent 19eae681340374d978b6b628f2047bf8f15a7fca. Phase XXIX proved physical bank replacement, but per-tensor Python descriptors consumed most payload gains. XXX replaces these descriptors with one immutable byte frame per actual native row and a small bounded archive format.

## Literature and engineering rationale

- [Safetensors format and source, Hugging Face](https://github.com/safetensors/safetensors): typed data, explicit bounds, no arbitrary executable objects. Our tree format additionally preserves native nested metadata and dictionary insertion order; it is **not** the Safetensors standard.
- [Brevis, Lossless Tensor Compression as Program Synthesis](https://arxiv.org/abs/2608.02162) (2026 preprint): data-dependent bit-exact transformation choices. Here only bounded raw vs zlib frames; no synthesized instructions or dependency.
- [NVIDIA nvCOMP checkpoint investigation](https://developer.nvidia.com/blog/cut-checkpoint-costs-with-about-30-lines-of-python-and-nvidia-nvcomp/) (2026 engineering report): information entropy and tensor representation affect compression. Our measurements are CPU episodic buffers, not GPU checkpoint bandwidth.
- [ULPack](https://arxiv.org/abs/2610.14184) and [NeuralZip](https://arxiv.org/abs/2610.09916) (2026 preprints): reference-conditioned deltas and shared exponent codebooks motivate later exact checkpoint stream experiments. Not implemented here.
- [Spens & Burgess](https://pmc.ncbi.nlm.nih.gov/articles/PMC13447824/) (Nature Communications 2026): hippocampal compressed detail reconstruction. Here all details preserved exactly, no semantic reconstruction.

## Codec and boundary

Little-endian v1 typed binary, fixed finite set of supported native CPU tensor dtypes, shape and exact value bytes. Typed bool/None/signed i64/float64/string/bytes/tuple/list/dict. Preserve ordered dictionary keys. Frame stores raw length plus raw or bounded zlib payload, choose smaller exact representation. Strict 16 MiB per row, 8 MiB per tensor, 64 MiB total encoded and decoded bank budget, 256 records, 20 levels, 65536 nodes; reject duplicate keys, unknown tags/rank/dtypes, truncated/trailing data, oversized shape/materialization, zlib streams that exceed or fail framing. No pickle or class loading in episode archive. Exact native data digest after decoding. Format includes magic/version, expected native logical SHA256, frame count and sizes, outer SHA256 checksum. Corruption checksum is not authentication: an independent expected digest and identical current native ordered payload are required before admission. Only explicit disposable owner replacement; still forbids store, REM, repair and generic logical fingerprint/export unless unpacked. Archive opens with exclusive creation, no overwrite. Little-endian hosts only; no cross-endian claim.

## Actual evaluation

Six native fixtures (3 seeds × contiguous/interleaved declared synthetic trajectories), 48 actual terminal episode rows. Each dense, XXIX descriptor, new frame, and new archive-restored arm starts from actual identical native trained checkpoint. Native graph, physical Life ticks and isolated strict SWR with actual language apical callback (not physical sleep) compare exact raw outputs, native weight and bank digests. Actual source tensors are released, no hidden decoded cache. The corruption control flips archive checksum and verifies the unchanged actual native state before correct portable restore.

| Accounted per owner, summed over six matched fixtures | Bytes |
|---|---:|
| Dense tensor backing storage alone |184,320|
| Dense full accounted data tree incl tensor backing |306,930|
| Phase XXIX descriptor-backed accounted data tree |273,270|
| Phase XXX frame-backed accounted data tree |72,671|
| Actual encoded row frames |70,031|
| Actual portable archive bytes incl file framing |70,649|

**76.32% less accounted data-tree memory than dense**, **73.41% less than descriptor-based XXIX**. This is measured shallow Python object/data-storage accounting within the bank, not process-wide RSS, GPU allocation or training peak. 768 original tensor objects released across actual frame and archive replacement (384 each). 288 matched physical ticks per arm (1152 actual across all 4 arms), 48 matched graph results per arm, 6 matched isolated native SWR calls per arm, 54 actual apical updates and **9 actual accepted attested CA3 transitions** per arm in contiguous cohorts; interleaved cohorts have zero accepted transitions. All four arms agree exactly; all six corruption attempts rejected without mutation. 9672 on-demand decoded row materializations across frame and restored archive reads. No throughput speedup demonstrated. No full model checkpoint compression, native live writable episode bank, production durability or generalization claim.

## Artifacts

- Raw compressed fixture results: `cam_phase30_episode_frames_2026-12-28.json.gz`, SHA256 `330f2b8e746756b60f2b585b46e2c3f3011a887f00ef49e7f645b1dbc93d87c5`.
- Independent audit: `cam_phase30_episode_frames_audit_2026-12-28.json`, SHA256 `f0974c699556c880467a4815ad3209a871fc8a8cb60efc4febfeffaf251504b9`.
- Runtime source SHA256 `15075894074c8969e88a505549e1ab285e70dfc1465fb0a94c9fb1aed05de0bf`.
- Reproduce: `python -m tools.probes.cam_native_phase30 --out /tmp/phase30.json`; `python -m tools.probes.cam_phase30_audit --input /tmp/phase30.json --out /tmp/phase30audit.json`.

## Regression gates
- CPU contracts + all CAM tests: **3274 passed**, 8 skipped, 15 subtests passed (295.43 s).
- NightLab/native generation: **1007 passed** (79.44 s).
