# CAM LXII: bounded streaming exact native checkpoint delta, shifted-ID candidate search
**Experimental exact archive transport. Real lower codec working-set peak and faster encode on small native files; separately verified above prior 64 MiB bound.**

Stream actual stored PyTorch ZIP member data and exact gaps in bounded 1 MiB chunks. Index reference chunks by size and content SHA, then verify matched raw bytes before copy. Nonmatching chunks choose shortest among raw/zlib, byteplane zlib and XOR reference zlib/byteplane zlib, using same member ID and up to two sparse signature buckets as bounded candidates (maximum three reference candidates). Optional `adjacent_refs=True` appends neighboring numbered Torch storage IDs (same position/extent) only when shortlist capacity remains; this handles insertion-shifted IDs. It never replaces existing candidates or asserts content identity, so the optional candidate search cannot increase selected payload for identical fixed inputs. Validate stored members, CRC/extent, full external base/target/archive SHA at encode/decode, and recheck source hashes before publishing via exclusive hard link; no pickle deserialization or path extraction, no overwrite. Codec bound 8 GiB and bounded member/record count; actual evidence below is smaller, and native trusted loader remains sole state receiver.

## Actual native results

Fresh seeds397/401/409, 424 actual learning ticks to produce six native checkpoints. Compare in alternate order three isolated codec arms: ordinary stream, optional neighbor stream, existing bounded v2 codec (64 MiB cap), all byte-identical target reconstruction then actual native checkpoint admission, exact normalized runtime, 432 matched real Life ticks, 144 native DHT/PPR query pairs and 9 isolated native SWR calls. No actual G3 master used.

| Measured native target aggregate / three fresh fixtures | Value |
|---|---:|
|Raw checkpoint targets B|20,315,417|
|Independent zlib6 B|7,202,762|
|Bounded v2 delta B|3,922,186|
|Streaming delta B|4,754,204|
|Neighbor streaming delta B|4,319,015|

Neighbor option reduces ordinary stream delta 9.15% and independent target zlib 40.04% (incremental archive only; reference required); remains 10.12% larger than existing bounded delta. The bounded codec is a strong compressed-size baseline for small files.

| Fresh lightweight codec process, median (3 fixtures) | Stream | Neighbor | Bounded v2 |
|---|---:|---:|---:|
|Peak process VmHWM MB (decimal)|27.795|27.783|62.304|
|Encode seconds|.683|1.011|3.975|
|Decode seconds|.050|.049|.059|

Neighbor median peak process VmHWM is 55.41% lower and encode 3.93× faster than bounded v2 in these isolated tests, at 10.12% additional archive size. Ordinary stream is faster still but larger; benchmark choices trade these costs. Timing is actual native-file codec runs in fresh lightweight subprocesses with **no model/Torch import**, tested sequentially, alternate order and single CPU thread. Baseline process VmHWM about24.3 MB. Preliminary Torch-worker ru_maxrss inherited the parent's 338–436 MB high-water mark and could not distinguish codec allocations. The final Linux /proc/self/status VmHWM records process-local high-water mark, separate from resource inherited peak; no claim about full native model resident memory, allocator, GPU or system RSS.

## Separate larger generic Torch ZIP fixture (NOT native G3)

Actual 79,693,848 B (~76 MiB) Torch stored ZIP, above old codec's 64 MiB bound; two localized tensor edits and insertion shifting storage IDs. Both streaming arms byte-exact.

| | Ordinary stream | Neighbor stream |
|---|---:|---:|
|Delta B|1,788,088|331,165|
|Peak codec process MB|33.993|35.041|
|Encode s|.811|.834|
|Decode s|.346|.369|

Neighbor improves this exact target's delta size by 81.48% vs ordinary stream with modest additional encode cost and process peak. Copy records recover 77,594,635 logical B via authenticated exact reference content; two changed 1 MiB chunks use bounded candidate XOR byteplane rather than raw byteplane. This fixture shows the shifted-ID opportunity; it is not evidence of universal checkpoint compression or actual G3 capacity. Larger real files and user hardware remain to be tested.

Independent audit verifies actual native runtime/read receipts and target SHA agreement, exact per-mode logical/record/header/payload accounting, no overwrite/corruption rejects from focused tests, source-specific size bounds, and explicitly separated generic workload. Source SHA ab37a7970c6b241b06c4efd55582d217f4862ddd3485d6c590eada7107575461; [raw gzip JSON](cam_phase62_native_streaming_checkpoint_2026-12-28.json.gz) SHA 81d86b8ee3b2f9bea4ee37f69952a1d3fd4d940c80a6bca5e6d8d31e16a7c0b6; [independent audit](cam_phase62_native_streaming_checkpoint_audit_2026-12-28.json) SHA b84452c8a9ad52a29ee9aaae2dfce4fb6fd3ddff0e8f09fc57ed4230335de3d8. Unit3 passed.

## Research
- [ZipNN lossless AI model compression](https://arxiv.org/abs/2411.05239), [ULPack reference-conditioned compression (2026)](https://arxiv.org/abs/2610.14184), [NeuralZip (2026)](https://arxiv.org/abs/2610.09916), [Brevis bounded tensor compression (2026)](https://arxiv.org/abs/2608.02162).
- [PyTorch serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization.html). This chunk archive solution is distinct, no external model or provider involved.

G3_tested=false; release_permitted=false.

Local CPU contract: 3384 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
