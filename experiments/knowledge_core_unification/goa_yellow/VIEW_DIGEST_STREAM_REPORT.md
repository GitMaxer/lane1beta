# Canonical GraphView digest: long-identifier allocation diagnosis and streaming candidates

**Actionable serialization locus, not HKB/core/graph math.** Existing public successful cardinality finish calls `GraphView.view_digest`, implemented as `asdict(self) → json.dumps(... ensure_ascii=False, sort_keys=True, compact separators, allow_nan=False) → record.encode() → sha256`. HKB Map construction and import already excluded from query measurements. All three prototypes preserve canonical UTF-8 bytes and SHA256, exact public result/receipts/work, no schema/hash/identifier normalization/cache, no byte cap or default change. They remain optional internal serializer implementations only, and do not replace current view verification or grant execution authority.

## Exact locality and design

Actual HKB fields are immutable strings. `dataclasses.asdict` creates structural dictionaries/tuples but string object identity remains identical in all seven measured cases. The excess long-ID allocation occurs when repeated IDs are serialized into one wide Unicode Python string and then encoded to one UTF-8 byte stream. SHA256 itself requires negligible incremental allocation. Direct traced phase measurements (incremental peak over current previous phase; don't sum increments):

| Actual case | Canonical UTF8 MiB / text object MiB | asdict peak increment MiB | dumps increment MiB | encode increment MiB | Complete phase peak MiB |
|---|---:|---:|---:|---:|---:|
|8 source-rich prefix65536 Unicode|9.30 / 26.26|0.008|31.80|26.26|52.53|
|128 source-rich prefix8192 Unicode|15.15 / 42.81|0.077|47.29|42.81|85.65|
|128 functional-pair prefix8192|15.26 / 43.14|0.079|47.29|43.14|86.31|
|4096 source-rich prefix1|1.29 / 2.53|2.129|2.623|3.788|6.57|
|4096 functional-pair prefix1|1.26 / 2.47|2.124|2.576|3.713|6.44|

Original hash stage incremental ~0.0003MiB. Python Unicode representation width matters: encoded bytes smaller than wide text object, encoder temporary buffers raise incremental peak. Full public sham (constant invalid digest, diagnostic only) removes allocation; exact result equality only after restoring true digest. Do not remove digest in real output.

Candidates in `view_digest_stream.py`:
- `asdict_iter`: retain exact asdict semantics, standard `JSONEncoder.iterencode` and hash each UTF8 chunk; no aggregate text/bytes, but O(n) structural asdict retained.
- `lazy_fields`: standard encoder `iterencode(view)` with shallow conversion of exact GraphView/EdgeRef/SlotEvidence/SeedHit/ExtractionCost dataclasses when visited; no full structural asdict, no aggregate text/bytes. Standard escaping/float/key sort preserved. Peak driven by largest scalar encoding and current stack/local row structures plus existing query work, not repeated whole text. Intended only exact typed GraphView, not arbitrary malformed external Python objects. Best memory extreme.
- `record_chunks`: standard C JSON per fixed scalar row, streamed sorted root/slot/tuple punctuation and leaves (slot edge_ids never dumped as a whole), preserves bytes for current typed shape; rejects unsupported non-scalar/collection shapes. Holds one fixed row encoding + UTF8 (could be several very long identifiers), not whole view. CPU/memory tradeoff, more manual structural serialization; experimental only.

All hash bytes still processed in canonical order, no repetitive-ID compression changes digest. No claimed constant bound in number/length of arbitrary scalar fields, no hard byte/elapsed-time cap. A 65k Unicode identifier still creates nontrivial encoding. No new logical-unit charge or savings asserted because digest serialization existing output bookkeeping is not represented by row logical ledger.

## Independent exactness and panel

Six targeted package test groups passed: canonical bytes joined only in tests for actual 1/8192/65536-character Unicode IDs, astral/combining/quote/backslash/control/NUL/U+2028/U+2029 strings, 32 fresh actual maps, complete/empty/truncated views, actual navigation-derived floating score and negative-zero formatting, NaN refusal, identical full public `CognitiveResult` including witness/receipts on both legacy and large cardinality under each candidate, and patched `asdict` refusal proves lazy/record never call aggregate conversion. Same exact pinned external HKB core. Candidate code unchanged during measured panel; final two test-only assertions added independently.

112 fresh process jobs /7 cases: 5 arms ×2 CPU-process replicates ×4 (first +3 warm) =280 timed dispatches,35 separate Python trace jobs,7 direct phase jobs. Deterministic shuffled order, actual HKB Map same explicit direct request/cap; verify full `CognitiveResult` equality after measuring against original (sham only with digest restored), all counts/charged work/digests identical. Full menu/import+actual HKB setup excluded query timing, GC before each call, process CPU time rather than wall, untraced RSS high-water, trace memory only. First query after setup not cold disk. Median two-process warm max/min ratio1.112, max1.822; measurement variance and heterogeneous tiny panel preclude universal latency claims. Raw and summary retained; explicit package-root/reference reproduction.

### Measured full public Python peak MiB / warm CPU ms (same exact result)

| n/family/prefix | Original | asdict_iter | lazy_fields | record_chunks | No-digest sham |
|---|---|---|---|---|---|
|8 source-rich/65536|52.545 / 42.72|1.153 / 20.07|1.148 / 22.21|4.520 / 21.14|0.024 / 3.44|
|16 source-rich/1|0.056 / 0.61|0.039 / 0.83|0.034 / 0.74|0.034 / 0.60|0.034 / 0.52|
|128 functional-pair/8192|86.362 / 52.65|0.283 / 53.77|0.208 / 49.42|0.627 / 41.47|0.103 / 11.45|
|128 source-rich/1|0.320 / 2.72|0.179 / 2.96|0.171 / 2.93|0.171 / 2.32|0.171 / 2.43|
|128 source-rich/8192|85.747 / 52.54|0.320 / 42.17|0.246 / 42.41|0.665 / 44.21|0.171 / 11.79|
|4096 functional-pair/1|7.282 / 52.34|2.972 / 82.25|2.642 / 77.52|2.642 / 64.10|2.642 / 41.57|
|4096 source-rich/1|7.281 / 121.20|4.519 / 145.39|4.519 / 94.28|4.519 / 74.76|4.519 / 75.62|

Lazy n128 source-rich prefix8192 peak ~349× lower, functional-pair ~416×, n8 prefix65536 ~45.8×. Long Unicode aggregate lazy old/new Python peak ratio140.3×, warm CPU ratio1.297×; **not universal speed**: ordinary 4096 functional-pair warm CPU regresses 52.34→77.52ms, tiny ordinary source-rich also slower; 4096 source-rich happens faster. Record-chunks higher peak for extreme max row (n8/65536 4.52 vs1.15MiB lazy) and normal functional pair regression, but observed aggregate CPU old/new1.306; preserve experimental negatives, not preferred memory mode. Conservative asdict_iter long good, normal slower aggregate (old/new0.764). Short Unicode normal full peak reduced to query's existing non-digest floor on lazy/record (equal sham), no HKB Map memory removed. Measured untraced RSS high-water growth prefix8192 original ~8.7–8.9MiB vs streaming0 above setup watermark; n8 prefix65536 all measured growth0 due huge Map setup peak, proof RSS growth alone misleading. Full raw cold CPU/wall/RSS/retained allocation included; no conversion to energy/ATP.

## Recommendation

Use `lazy_fields` as explicit memory-priority opt-in for verified LargeCardinalityIntent only, preserve shared `GraphView.view_digest`/legacy default and all HKB/native contracts. For generic arbitrary legacy dataclass serialization permissiveness, `asdict_iter` is closest exact existing conversion; no broad substitution. `record_chunks` remains experimental given memory-worst extreme and heterogeneous CPU. Root integration should expose explicit string enum and independently validate current view, exact result, cap/foreign/partial/zero behavior and no stock fingerprint admission; no digest cache. Long-ID memory issue is specifically in GOA local serialization, not HKB Map setup (which may independently allocate large identifier bytes outside query). No hard byte/time/DoS cap claimed; ecosystem-wide identifier admission policy separate.
