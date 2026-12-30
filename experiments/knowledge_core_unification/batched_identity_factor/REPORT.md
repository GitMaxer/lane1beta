# Wave6b — exact batched bit-packed identity MAP geometry

Detached research-only continuation of `bounded_identity_factor` (previous exact source SHA-256 `c103dc52c07a6de7bf270226dc5397815ff5bc496d5d439bf8e55fa1f5508e43`) and Orange HDC `0b4f3781666a6310b230a39e29d286fe84166d54`. Shared source used for exact Blue typed identities/geometry, native runtime unchanged. No token IDs, teacher answer, source authority model, native hook, live training or GPU.

## Mechanism and limits

The donor returns deterministic signed int8 MAP factors. With +1 encoded as one bit, multiplication is XNOR, not XOR; mask padding bits exactly for non-byte-aligned dimensions. Cache the anchored reference as a **packed derived geometry**, not another raw sign array. Per current batch, resolve every exact source claim independently before any cache access, then vectorize unpack across unique *derived sign bytes*, not identities or authorities. Separate current source receipts remain distinct even if factor bytes coincide; immutable raw bytes may be shared. Reuse an observation canonical SHA within the request only for the identical immutable observation object after EACH independent current-source check. The canonical SHA implementation is the exact body of pinned `typed_geometry.Observation.receipt_sha`, invoked only after same-operation `Binding.explicit` already validated all fields; avoid redundant second validation, never skip source/pin/field validation. Full rich A/B/role/path controls check equivalence and reject malformed fields before cache mutation. Each output raw SHA independently verified against expected cached digest.

Chronological local LRU staging and all-warm no-cache-copy fast path. Publish only after every requested receipt and expected factor hash succeeds; stale/foreign source or corrupt digest yields no local cache change. Scalar path avoids copying whole LRU and uses exact `bytes.translate` for <=2048 dimensions (microbenchmark arithmetic only), uint8 in-place arithmetic above. Exact PID/thread/task ownership remains, explicit close and stale proof refusal, actual source pin revalidated on each request. No arbitrary concurrent mutation, malicious same-process code, or cross-owner claims. Max entries 4096, explicit packed sign payload max8MiB, separate bounded anchor packed payload <=8192B+32B hash, per cache digest 32B; max request 1024 rows and explicit raw output payload cap up to64MiB (default8MiB). This bounds logical requested raw factors, not every Python object/temporary array or RSS. Stage copies bounded LRU metadata on misses only; all-hit path does not clone unrelated inventory. Source and geometry receipt hashes are not scientific truth or external authentication.

## Evidence

`tests_v5.log`: 8/8 PASS, dimensions1/7/8/9/16/63/64/65/516/527/2048/65536, packed XNOR vs independent signed product, exact prior scalar LRU chronology and eviction, complete receipt fields, alias/no authority, corrupted cache/ref rollback, foreign thread/task, invalid budget, disabled cache, rich typed A/B canonical receipt and malformed early refusal. No native owner touched.

`results_qualified.json`: six fixed panels, 1,280 explicit current source records across fresh scoped owners, 10,752 requested cold/warm positions per arm (four original 1,024-position panels =4,096 positions, larger 512-source/4,608-position panel, rich typed 256-source/2,048-position panel). Stock, prior scalar packed, new scalar and new batched complete canonical receipt bytes/geometry hashed equal, including source/identity/claim/reference/factor SHA. All comparisons retain actual donor authority checks. Five rotated timing repeats (four for the larger inventory), one CPU thread. Ratios >1 favor new batch:

| Seed | D | stock cold / batch | stock warm / batch | prior packed cold / batch | prior packed warm / batch |
|---|---:|---:|---:|---:|---:|
|9131|516|1.52|1.06|1.75|1.57|
|9133|516|1.55|1.10|1.67|1.52|
|9151|2048|1.50|0.71|1.69|1.13|
|9157|527|1.66|1.08|1.59|1.43|
|9173|516|1.63|1.04|1.70|1.45|
|9181 rich|516|1.61|1.16|1.73|1.44|

Cold improvement robust in these runs; warm often comparable to stock but 2048D stock remains faster, timing varied across repeated host measurements (previous runs recorded separately). Prior packed consistently slower in final panels. No universal warm stock, RSS, end-to-end organism or GPU performance claim. Derived memory at 128×516D 66,048 raw bytes vs 8,320 packed signs +4,096 row hashes +65 reference signs +32 ref hash =12,513B (81.1% smaller numeric payload); no Python allocator accounting.

`cap_proof.json`: separate actual donor 4,096 **distinct current sources** (full source/anchor capacity), exact 8,192 cold/warm positions per arm, all four arms identical SHA. Capacity cache full, revoking one source then mixed valid/stale batch refused atomically with unchanged stats. 4096×516 raw2,113,536B vs packed266,240+131,072 hashes+65+32 reference =397,409B (81.2% smaller numeric payload). Single capacity pass stock→batch cold .787→.462s (1.70×), warm .248→.197s (1.26×), previous packed .887/.330s. Not a stable timing claim. Peak 60,524KiB for the entire multi-arm process, NOT arm-specific memory comparison. Total 18,944 cold/warm compared positions per arm across the six panels plus capacity proof, not distinct independent data or training.

`decode_microbench.json`: 516/527/2048D translate exact and faster than original scalar unpack in this arithmetic-only microbenchmark, 8192D inplace preferred. Do not equate geometry arithmetic with exact source validation or native latency.

## Integration/reproduction

Add only this report/checksum-listed final source/tests/compact evidence under `experiments/knowledge_core_unification/batched_identity_factor/`; keep prior `bounded_identity_factor` bytes untouched. Intermediate tuning source/results in local scratch are historical, not alternate promoted versions. `PYTHONPATH` must include this and prior bounded directory, exact Orange `orange_hdc`, exact shared `blue_hmce_identity`, `blue_hmce_engineering`, repo root. With one CPU thread, `pytest -p no:cacheprovider -q test_batch_factor.py`; `python benchmark.py results_qualified.json`; `python cap_proof.py cap_proof.json`; `python decode_microbench.py decode_microbench.json`. Programs are detached source-checking and geometry tests; no physiological acquisition.
