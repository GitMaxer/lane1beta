# CAM LIV: exact content-addressed native checkpoint trajectory deltas
**Default off standalone archive utility; every target file is bit-identical.**

The factory synthetic fixture lacks a valid trained column mapping, so the first checkpoint is produced only after real native old warmup learning; the original strict checkpoint validator is never bypassed. Subsequent actual native learning waves create a trajectory of three self-contained native checkpoints. The reference codec operates on exact bounded (≤64 MiB) uncompressed PyTorch ZIP archive members, verifies local headers and CRC, and never deserializes pickle or executes code. The receiver reconstructs the exact original native file before the unchanged weights-only native loader validates it.

The codec compares six reversible choices: segmented v1; shared selected XOR; shared all XOR; shared selected XOR/byteplanes; independent byteplanes; independent compressed body. The crucial refinement is content-based copy across shifted member/storage IDs, using exact SHA-256 of whole member bytes and exact extent (not index or semantic guess). For non-identical members of the same size, sample comparison merely ranks up to three candidate XOR references, including same-name when available; the actual compressed sizes choose the smallest representation. Byteplane transpose is exactly reversible regardless of underlying dtype (only valid 4-byte alignment). Shared compressed metadata/body avoid v1 per-segment fragmentation. Encode chooses the smallest actual resulting archive, including independent fallback. v1 decoding remains supported. All six v2/legacy variants independently roundtrip in unit tests. External trusted base, target and delta SHA are required; bounded extents and exact final SHA are checked before output. File API writes complete bytes to a temporary file and publishes exclusively (no overwrite; same-filesystem hardlink).

An initial v1-only pilot was worse than independent zlib. Shared streams alone improved modestly; byteplanes improved more, and content-aligned reference reuse was decisive. Final results below are freshly rerun with the final exact source, not extrapolated from preliminary trials.

## Actual results
Fresh seeds 251,257,263. Nine actual full native snapshots (three per trajectory) produced by 234 actual warmup ticks +488 actual later training ticks. Six chained and six fixed-base target reconstructions exactly byte-identical; independent zlib snapshots all decoded exactly, and actual compressed base was decoded to the exact native base file for chained reconstruction. Twelve actual ordinary/reconstructed native checkpoint loads show identical normalized complete runtime SHA and matching native 576 Life read ticks, 240 native graph reads, 12 isolated SWR calls (not physiological sleep). 36 corrupted archive/reference cases reject, and exclusive output correctly rejects overwriting an existing native file.

| Actual three trajectories | Nine full files / archives |
|---|---:|
| Uncompressed native checkpoints |60,979,790 B|
| Independent zlib for all snapshots |21,511,019 B|
| Chained reference deltas + raw base |27,898,542 B|
| Chained reference deltas + compressed base |14,993,064 B|
| Fixed-base deltas + compressed base |15,160,447 B|

Compressed-base chain is **30.30% smaller than independent zlib for all snapshots**, **75.41% smaller than all uncompressed native snapshots**. Raw-base chain is larger than independently compressed snapshots; the comparison must include base strategy. Excluding base, six actual new target files total41,094,177B; independent zlib14,530,884B; independent byteplane-carrier14,067,978B; v1 segmented reference14,359,524B; final exact chosen reference delta8,012,929B (**44.86% smaller than independent zlib**, **43.04% smaller than independent byteplane**). Every final chain chose selected reference byteplanes. Actual exact copy references account for16,705,702 logical target bytes. Initial converter benchmark on these small CPU fixtures took3.73–3.88s to compare all candidate codecs and .0235–.0264s to reconstruct the archive in memory; no claim of faster encoding, whole-model inference or production-scale throughput. The compressed base must be available; dependency chain is a durability tradeoff, fixed-base slightly larger but fewer dependencies. The 64 MiB bound means this is not yet a full master/G3 codec.

Source SHA 6e144b230d990f8547f2ce97f8ee1f7c8771c44f787df2aca6f401ab831b45f8; [raw gzip JSON](cam_phase54_native_trajectory_delta_2026-12-28.json.gz) SHA d1f825439338c5b2c6efc9d984da148e31f99e8e8388a175719def550a17e336; [audit](cam_phase54_native_trajectory_delta_audit_2026-12-28.json) SHA 8f20cce39df30c3a8bdcb32627d9727b11f7150f55a7962c540c331904dd4be8. Unit14 passed.

## Research
- [ZipLLM USENIX NSDI26](https://www.usenix.org/conference/nsdi26/presentation/wang-zirui), [research repository](https://github.com/ds2-lab/ZipLLM), [tensor dedup and delta compression](https://arxiv.org/abs/2505.06252): content-aware storage and bitwise reference differences.
- [ZipNN](https://arxiv.org/abs/2411.05239), [NeuralZip](https://arxiv.org/abs/2610.09916), [Brevis](https://arxiv.org/abs/2608.02162): byte layout, reusable preparation and measured codec choices.
- [ULPack reference-conditioned checkpoint trajectories](https://arxiv.org/abs/2610.14184), [incremental tensor snapshots](https://arxiv.org/abs/2505.09810).
- [PyTorch 2.16 serialization](https://docs.pytorch.org/docs/2.16/notes/serialization.html): exact native ZIP storage extents. This is native archive byte reconstruction, not a reproduction of these external algorithms or reported ratios.

G3_tested=false; release_permitted=false.

Final source CPU contract: 3363 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
