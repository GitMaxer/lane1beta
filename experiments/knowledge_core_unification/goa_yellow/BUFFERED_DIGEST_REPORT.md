# Experimental bounded-buffer canonical GraphView digest — no integration

**Conclusion:** exact byte/chunk proof and strong extreme identifier memory reduction, but no robust Pareto dominance of existing explicit lazy streaming mode. Do not integrate a new mode or alter default. Primary fixed64k64 fails screen; secondary16k32 passes tolerant screen but was predeclared sensitivity, not selectable on held evidence, and strict matched CPU/memory dominance only 7/12. Preserve standalone module/evidence and prior streaming mode. Scratch exact current base `8a1a2e933edfc56af5702a544aa6f3b7018e745d`, tree `6eabed709c57f2e661a18e40b2202c1008b65aa7`, previous qualified GY26 opt-in serializer overlay (base large admission SHA445aa340, overlay b83f4c94 and stream 9bc58952). No root/branch writes, no shared GraphView property/HKB schema/stock/native/logical work changes.

## Exact mechanism and bound

`view_digest_buffered.py` fixed policies primary 65,536 conservative canonical UTF8 bytes +64 elements, secondary 16,384 +32. Standard C JSON per batched scalar/short fixed row (EdgeRef/SeedHit/ExtractionCost), sorted known fixed ASCII field names, compact separators, unchanged ensure_ascii=False/allow_nan=False. Root and slot fields streamed (large slot edge_ids tuple batched). A standard JSON array of prepared independent items encodes exactly the same comma-separated component bytes as the original canonical array; remove only outer ASCII brackets via memoryview, insert correct single commas between batches/streamed items. Oversized fixed row streamed field-wise. Long string split by Unicode codepoint width `(cap−2)//6`; each slice uses standard JSON escaping, strip slice quote pair and concatenate interiors inside one quote pair. For valid actual HKB Unicode, escaping is codepoint-local and UTF8 concatenation at codepoint boundaries preserves exact original bytes; no normalization/dedup/identifier changes. Invalid lone surrogate is outside actual HKB Map construction contract. Float representation via same standard JSON encoder, incl negative zero/NaN rejection. No whole-view string, bytes, aggregate asdict or persistent cache.

Scalar conservative UTF8 bound `6*len(codepoints)+2` (max six-byte control escape or ≤4 UTF8 bytes, quotes), int bit_length//3+3, finite double32, bool5/None4. Known fixed key length plus colon/commas/braces; array estimate includes outer brackets and item separators. Every individual actual C encoder invocation estimated ≤cap; also independent tests instrumented actual encoded length and rows, output chunks ≤cap. Overlong nontext scalar fails closed (actual typed GraphView counters ordinary). Policy bounds *encoded chunk data*, not Python memory, bytes of already-owned Map/view, interpreter overhead, temporaries, full elapsed time or DoS guarantee; one row/batch may have transient text representation overhead and memoryview owns its encoded buffer. No new logical-unit debit for serialization; existing result bookkeeping unchanged, no ATP claim.

## Independent correctness

Seven package tests pass: actual Unicode IDs 1/8192/65536, control/NUL/U+2028/U+2029/astral/combining and escaping, 48 fresh typed Maps and exact canonical bytes; fixed row and scalar upper bound across 1500+ samples, actual navigation-derived floats and negative-zero/NaN; tiny64-byte cap/one-row chunk and boundary cases; full exact current public result/witness/receipt/work equality; complete/zero/truncated view serialization; invalid policy and shape, instrumented C encoder output and array size cannot exceed selected bound. No serializer authority. Fresh panel additionally independently weighted exhaustive actual classifier representatives (duplicate-heavy) or one-row-per-source global identical proposition count (source-rich), exact currently verified view/cardinality/bytes/digest. 12/12 actual fixtures exact, 180 raw job outcomes and 48 separate chunk diagnostics all parity.

Chunk diagnostic example seed681139 (canonical bytes same across all):

| Actual case | Canonical bytes | Lazy chunk count / max bytes | Prior record chunks count / max bytes | Buffer64k64 count / max bytes | Buffer16k32 count / max bytes |
|---|---:|---|---|---|---|
|4096 functional-pair prefix1|1,326,225|192,778 /66|16,585 /312|461 /18,779|999 /4,694|
|4096 source-rich prefix1|1,352,578|192,698 /66|16,517 /318|397 /18,182|967 /4,465|
|128 source-rich prefix8192|15,882,596|6,202 /17,418|645 /104,754|6,277 /17,448|10,839 /5,803|
|8 source-rich prefix65536|9,751,872|562 /139,274|165 /835,890|1,089 /23,211|2,349 /5,803|

Large normal batches substantially reduce hash/encoder chunks but observed length bound setup itself costs CPU; extreme strings cap chunks at much smaller sizes with more calls. No claim fewer chunks = faster in all cases.

## Fresh predeclared measurement (no held-policy tuning)

Two seeds, six actual direct public-reachable cases each, five arms (legacy/lazy_fields/record_chunks/primary64k64/sensitivity16k32), equal same n×10000 logical cap. 180 deterministically shuffled fresh processes (480 timed first/warm dispatches in 120 untraced processes,60 distinct Python allocation processes); first after import/Map/binding setup, warmed repeated identical input with no result cache, GC before timing, process CPU and wall, untraced RSS high-water after setup, tracing separate. Full exact `CognitiveResult` equality vs unpatched public reference after timed work (scoped property override serves experiment only). Shared environment, independent chunk diagnostic short process may overlap experiment interval, no concurrent timed harness jobs; median two-process warm max/min1.261, max1.950. Absolute CPU noise acknowledged; no statistical speed universal claim. Raw, summary, independent oracle verify and chunks reproducible artifacts. Protocol fixed before execution.

All rows equal exact certified result/cardinality/digest/work, no quality mismatch. Median of two fixture seeds per family, **warm CPU ms / traced Python query peak MiB**:

| Actual rows/family/prefix | Legacy | Lazy fields | Record chunks | Primary64k64 | Sensitivity16k32 |
|---|---|---|---|---|---|
|8 source-rich/65536|36.76 /52.544|28.88 /1.148|30.43 /4.520|29.64 /0.167|29.60 /0.057|
|128 source-rich/1|2.86 /0.320|3.60 /0.170|3.13 /0.170|3.51 /0.228|3.43 /0.170|
|128 source-rich/8192|70.32 /85.746|52.70 /0.245|47.61 /0.665|60.58 /0.224|52.71 /0.170|
|128 functional-pair/8192|73.76 /86.362|50.57 /0.207|53.45 /0.627|49.68 /0.186|54.91 /0.103|
|4096 source-rich/1|94.11 /7.281|122.19 /4.519|86.70 /4.519|85.40 /4.519|112.78 /4.519|
|4096 functional-pair/1|64.92 /7.282|110.61 /2.642|77.81 /2.642|75.46 /2.642|96.36 /2.642|

CPU/peak ratios new/reference sum over same exact cases (lower better):

| Candidate/reference | Normal six CPU / peak | Long six CPU / peak | Extreme two CPU / peak | Strict pair Pareto count all12 |
|---|---|---|---|---:|
|64k64 / legacy|1.015 /0.496|0.774 /0.003|0.806 /0.003|7|
|64k64 / lazy|0.695 /1.008|1.059 /0.360|1.027 /0.146|5|
|64k64 / record|0.981 /1.008|1.064 /0.099|0.974 /0.037|6|
|16k32 / legacy|1.313 /0.493|0.759 /0.001|0.805 /0.001|7|
|16k32 / lazy|0.899 /1.000|1.038 /0.206|1.025 /0.049|7|
|16k32 / record|1.268 /1.000|1.044 /0.057|0.973 /0.013|4|

Strict pair Pareto means measured CPU and peak ≤ same reference, not statistical confidence. Primary all-sum vs lazy CPU0.826/peak0.892 (normal larger work dominates aggregation); but short128 peak +33.8%, long CPU +5.9% violate predeclared max peak1.10 and long CPU1.05. Normal CPU improves−30.5%, meaningful extreme memory benefit, but **screen fails**. Secondary all-sum vs lazy CPU0.949/peak0.858, no peak higher than lazy and long+3.8%/normal−10.1% pass tolerance, extreme~95% lower peak; nonetheless not strict universal Pareto, sensitivity only (no selection on held), long CPU aggregate slower, normal CPU vs strongest previous record control +26.8%. **No promotion** under requested strict quality rule. Typical normal memory is other query work floor; secondary extreme benefit only, variability large and extra manual string splitting complexity. Record chunks/previous lazy tradeoff retained; conventional legacy still strong CPU normal. Raw includes cold CPU/peak RSS; no energy claim. Example extreme n8 prefix65536 candidate16k32 traced peak ~0.057MiB vs lazy1.148 (~20× lower) but warm CPU slightly worse, not dominance.

## Decision and reproduction

Keep existing explicit `lazy_fields` memory-priority option and legacy default. Do not add new admissible mode or swap existing streaming internals. Preserve exact bounded buffered module/test/report as research candidate. If extreme scalar budget becomes actual deployment need, separately preregister secondary16k32 primary on **new** data and measure independently; not justified from current held sensitivity. HKB Map input/string bytes and global policy remain separate.

Files: `view_digest_buffered.py`, `test_view_digest_buffered.py`, `BUFFERED_DIGEST_PROTOCOL.md`, `benchmark_view_digest_buffered.py`, `summarize_view_digest_buffered.py`, `inspect_buffer_chunks.py`, `verify_buffered_panel.py`, raw/summary/chunk JSON, this report. Use explicit `--package-root <canonical root with exact serializer overlay> --reference <pinned core.py> --output <raw/chunks.json>` for benchmark/inspect; summary `--raw ... --output ...`; independent verifier `--package-root ... --reference ... --raw ... --chunks ...`. No branch writes. All outcome/digest/ledger parity exact, physical timings naturally variable.
