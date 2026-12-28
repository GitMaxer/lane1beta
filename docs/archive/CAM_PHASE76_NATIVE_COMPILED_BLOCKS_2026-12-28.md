# CAM LXXVI: exact compiled SBC block similarity with snapshot identity cache

**Experimental exact read-side computation, no demonstrated end-to-end speedup. Ordinary native method is untouched outside explicit disposable scope.**

For canonical fixed-width integer block code, pack into an integer bitfield. Ordinary equality uses XOR plus OR-spread to mark differing fields and bit_count; sparse DG activity metric uses actual inactive template and Jaccard of active-position bitsets. Binary operations reproduce native scalar comparisons exactly (including non-power-of-two block length tested). Compiled snapshot attests the actual native source/bucket graph and code geometry, packs codes and actual immutable tuple identities. Ordinary compiled mode uses value lookup; identity mode avoids repeated canonical validation for actual retained object identities, with bounded 128-entry strong-reference per-query fallback cache to prevent id reuse. Unsupported noncanonical arguments retain native fallback; stale actual eviction rejects. Only a temporary owner-aware method dispatch inside the explicit disposable trial; original method is restored, so no permanent experimental lookup inside the default native hot path.

## Actual fresh643/647/653 × loads8/32/64

312 stored actual terminal episodes, 1,872 actual training ticks in fixture construction. Nine distinct snapshot fixtures; four rotated repetitions of plain/observe/compiled/compiled_identity. 960 actual DHT/PPR query pairs per mode (3,840 across modes), 108 actual Life ticks per mode (432 total), actual downstream language evidence, native spikes and restored exact owner all match. Each compiled arm executed 17,688 native similarity calls in the timed query panel and 394 in real Life, zero unsupported fallbacks. Nine actual evicted snapshots denied. Pure scalar focused test checks 800 direct native comparisons across multiple block geometries.

Identity mode's timed query-only path hit native snapshot object identities 35,376 times (two code operands per actual similarity call). During actual Life evaluation, owner restore replaces code tuple object identities; it correctly uses value snapshot / bounded query identity fallback instead (214 value hits, 561 query identity hits, 13 new query packs). No assumed persistent identity across owner restore.

| Load | Median query-only plain | Observe | Compiled | Identity | Identity setup alone |
|---|---:|---:|---:|---:|---:|
|8|4.064ms|4.380ms|4.259ms|4.067ms|1.453ms|
|32|39.320ms|38.522ms|38.775ms|37.843ms|5.894ms|
|64|93.653ms|94.637ms|97.614ms|93.566ms|13.109ms|

Medians across three fixtures of four-repeat per-fixture median. Actual compile build 3.18–34.30ms. Median paired query-only plain/identity ratio 0.999×,1.035×,1.001× by load. Setup + query already exceeds plain for these measured medians; setup measurement excludes final full snapshot digest on exit, which adds further overhead. No claim measured end-to-end speedup, no GPU acceleration. Query-only minor variation/possible caching improvement is insufficient to adopt this guard-heavy opt-in route. Keep plain native default; future closed same-snapshot batch validation or immutable storage can investigate the guard/setup cost, not waive it.

Source SHA f78a922a6fa0dcd83fdf16483a25140353d6a22aab0888126fc2e02bb43538a9; [raw gzip JSON](cam_phase76_native_compiled_blocks_2026-12-28.json.gz) SHA 368422d93eda38b35051f8a360498c33e846b094bee5b4a8a96b64ddd541c344; [independent audit](cam_phase76_native_compiled_blocks_audit_2026-12-28.json) SHA 0fb7db4f0bd85930fdcb71179985f8648c3bef7851009b5c2d9051314287a449.

## Research context

[HyperSpace modular VSA benchmark](https://arxiv.org/abs/2604.15113) separates individual operator complexity from system-level similarity and clean-up costs; [VSA capacity analysis](https://arxiv.org/abs/2301.10352) and [linearithmic VSA clean-up](https://proceedings.mlr.press/v284/liu25b.html) address different representational/coding choices. This experiment preserves exactly the existing native SBC similarity; it is not a new HDC codebook or clean-up architecture.

G3_tested=false; release_permitted=false.

## Local gates
Focused 1 passed; full CPU contract selection plus CAM tests: 3,411 passed, 8 skipped, 15 subtests (404.79s). Separate NightLab/native generation selection: 1,007 passed (87.06s). Counts are not additive.
