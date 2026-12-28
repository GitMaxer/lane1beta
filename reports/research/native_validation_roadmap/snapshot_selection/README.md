# P1 — mixed private snapshot selection: byte-budget planner, no-go for runtime

**Итог:** detached planner готов, 14/14 unit tests (включая 70 exhaustive oracle scenarios). На восьми реально измеренных historical tensor samples, условно считаемых независимыми 1 MiB storage, выбор двух `w_fb/u_syn` имеет модельную экономию **6.048 ms** одного guarded packet encode+decode при 2 MiB raw budget. Это лучше uniform first-fit (3.529 ms) и модельного all-or-none (0), однако exact planner равен greedy на **всех** 0–8 MiB бюджетах. Нет доказательства ускорения native mixed snapshots, выбора по actual clone cost, улучшения RSS или преимущества сложного solver над простым. **Не активировать runtime, не менять defaults.** 

Исходный P1: [optimization notes 3483767](https://github.com/GitMaxer/lane1beta/blob/3483767735bd49e0edbdc2531bdf9b4c806b11c3/reports/research/optimization_research_20261228_1h/NOTES.md#p1-mixed-snapshot-selection-with-a-measurable-budget-not-blanket-uncompressed).
Текущий source [4aa429014f4a06ddc96b5140081389e98d477b6b](https://github.com/GitMaxer/lane1beta/commit/4aa429014f4a06ddc96b5140081389e98d477b6b). Исторический фактический comparator: [codec tournament 5d2774d](https://github.com/GitMaxer/lane1beta/tree/5d2774dd99677c881d367152a816d39e40c0d6fb/reports/research/native_snapshot_codec_tournament) (source 66bd740, 4×512, seed71). **Новых измерений Flat или GPU нет**, только чтение текущей реализации, реанализ архивной квитанции и стандартный Python unit testing. Не копировались codec implementations, dependencies, protected checkpoints или данные пользователя.

## 1. Контракт текущего native stock

Проверены неизменные source sections [generation_snapshot_budget.py](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cortex/generation_snapshot_budget.py) и [moe_cortex.py:805–905](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cortex/moe_cortex.py#L805-L905):
- У budget одна read-only CPU greedy (beam=branch=1) evaluation, owner/receiver, thread/task and context nonce, no-grad, top-level lease, reused or foreign owners rejected. Default stock zlib1 private transient snapshots, не public checkpoint.
- Только CPU float32 `u_syn` и `eligibility` >=1 MiB codec cutoff. Same tensor object identity dedup; distinct tensor wrappers sharing source storage, noneligible view alias reachable through containers, noncontiguous, non-base offset, storage size mismatch, gradient/inference/conj/neg, mixed device — conservative stock fallback на весь eligible snapshot. 
- Native all-or-none reserve of sum of unique eligible clone payloads. Clones actual fresh bytes; no cache of learned weight bytes. Release **по жизни owned clone storage**, а не object wrapper — view/traceback may retain payload. Multiple live snapshots of same source separately charged (fresh allocation). Partial clone allocation failure: tracked completed clones may stay charged until actual destruction, no exposed partial memo. `_accounting_valid=False` fail closed. Owner end invalidates nonce, not release charge of a still-held storage.
- Raw allowance is `max_uncompressed_payload_bytes` — НЕ total process RSS, not raw minus compressed byte delta. Packed bytes, packet metadata, allocators, compressed working memory, decode scratch, repair/durable backup and other live tensors remain outside this specific cap.

The detached code uses this meaning of budget, not the superficially attractive `raw−compressed` delta as charge. For a real 1 MiB item compressed to 1048575 B, 1 byte of remaining budget must still refuse raw. Additional mixed resident payload is reported separately for conditional observed items; scratch and allocator costs remain unknown.

## 2. Planner and safety model

`Item` = key, exact raw bytes, measured compressed payload bytes, packed and raw guarded round-trip ns. Benefit `v_i = packed_ns − raw_ns`, objective Σv under Σraw_bytes ≤ budget remaining. Negative/nonpositive estimated benefit stays packed even if cap large. Pareto dominance bounded exact 0-1 planner works in integer byte units, no coarse bins. Tie: prefer higher benefit, lower reserved bytes, then deterministic lexical task paths; exact frontier cap 50,000, item cap 24, refusal rather than partial optimum. Compared with stock all-or-none over the supplied model items, uniform canonical first-fit ignoring cost, density greedy (only positive benefit, exact rational ratio). For uniform equal size, rank-by-positive benefit solves exactly, so no additional solver is justified on this sample.

Separate detached `Fact`/ledger admission model supplements pure cost planner, but never allocates, compresses, stores or restores tensor bytes. Caller-attested inventory includes path, distinct object/storage identifiers, bytes, version, exact raw SHA, CPU/FP32 and safe geometry flags, plus reachable noneligible tensors. Same object with exact same receipt charged once, different source wrappers sharing storage refuse even when one path ineligible. Identical digest across distinct storage is **not** dedup. Unknown/mismatched path+digest+bytes performance row stays packed; known-cost payload summaries explicitly only cover priced items, not total snapshot. 4096 inventory and table rows max, 4096 lifetime allocation tickets, 4096 refs per modeled allocation; exceeding bounds fails closed, no reusable ticket within lease. The model invalidates plan on changed owner/nonce, any fact/version/raw SHA/geometry, new live budget epoch, table or accounting failure. Owner end does not free modeled held storage. Atomic reservation simulates all new clone storage IDs or none; retained references incur budget until dropped. Source identity ≠ new clone identity. Simulated alias/refcounts are **not native weakref evidence**, and safe geometry flags are caller attestations, not a new native admission checker.
- No snapshot bytes copied; no mutation of an organism, no monkey patches, no altered native ownership, checkpoint encoding, SHA guards or rollback.
- Actual implementation would have to preserve all source snapshot guards above, independently inspect actual storage and owner/thread/task, acquire reservation atomically, clone then publish one mixed memo only after every allocation/codec succeeds; on failure preserve stock semantics and actual lifetime finalizers. A detached ticket ledger cannot substitute for real `weakref.finalize`, actual allocation cleanup or fault injection at native entry.
- Full exact digest per candidate could cost more than observed micro savings. It binds performance data to exact content in this conservative design, never replaces runtime integrity checks. No stale cost policy generalized by matching only digest of another tensor or by a version-only hit.

## 3. Historical evidence and limitations

Official [receipts.tar.gz](https://github.com/GitMaxer/lane1beta/blob/5d2774dd99677c881d367152a816d39e40c0d6fb/reports/research/native_snapshot_codec_tournament/receipts.tar.gz) read directly; 46630 bytes, SHA256 `7aced5d18d2bf711c4b860fe25b62325e4986e5e6b5e1d9938cc9e88bd92fa58`. Internal `codec-stock-pilot.jsonl`: 78228 bytes, SHA256 `46db9034ad68704e628214aafda01cfa43c5a0af8d695b8a4151b8cf57493ee9`. Archive verified and parsed without extracting anything to filesystem. 48 exact micro rows (8 actual 512×512 × 4-byte tensors ×6 codecs) matched by path/shape/raw hash; compare only observed bounded experimental zlib1 and raw packet, one measurement each. Historical micro explicitly selected first 4 distinct tensor objects per field on separate actual native generation. **Object distinctness ≠ proven storage disjointness**: source storage IDs, versions, lifetime overlap and per-object pack/unpack multiplicity were not logged. Reanalysis therefore treats eight observed object-path rows as *conditional* independent 1 MiB items for cost-only replay. We do not synthesize source IDs/version/hash beyond measured SHA, claim all eight are simultaneously eligible real storages, or extrapolate to full native inventory. No raw model weights in archive.

Guarded historical zlib1 micro encode + decode includes packet and SHA guards, not stock native unbounded zlib1 + tensor reconstruction. Raw micro packet contains byte payload copy/guarded decode, **not** `value.detach().clone()`. This paired cost objective is only descriptive sensitivity of that micro path, not native Δt. Real pack calls aggregate (48 per eval, 48 MiB input) vs unpack (32), no per-item multiplicity available. Do not multiply micro values by 48, 32, 3 snapshots or 16 zones. Raw budget actual 3 unpacked snapshots, peak reserve 48 MiB = 50331648 B, zero live at exit, cap 256 MiB = 268435456 B. Those are historical measured whole-policy facts, not mixed allocation.

| Actual source path | raw bytes | zlib payload bytes | bounded zlib e+d ms | bounded raw e+d ms | modeled saving ms |
|---|---:|---:|---:|---:|---:|
| columns/0/w_fb/u_syn |1048576|127937|5.367|2.093|3.274|
| columns/0/w_fb/eligibility |1048576|4596|2.360|2.105|0.255|
| columns/0/w_rec/u_syn |1048576|5109|2.421|2.806|-0.385|
| columns/0/w_rec/eligibility |1048576|4596|2.301|2.120|0.181|
| columns/1/w_fb/u_syn |1048576|128078|5.887|3.114|2.773|
| columns/1/w_fb/eligibility |1048576|4596|2.468|2.364|0.104|
| columns/1/w_rec/u_syn |1048576|5109|2.192|2.225|-0.034|
| columns/1/w_rec/eligibility |1048576|4596|2.121|2.057|0.064|

Historical measurements are single timing pairs, not independent replications. Repeated raw digests on near-zero fields are not proof of alias or equivalent tensor ownership. Total measured compressed data 284617 B; treating all eight as raw gives 8388608 B. Raw/compressed bytes exclude guards and headers, not RSS.

## 4. Conditional replay, code verified

Budgets in **bytes**; model estimates ms one guarded round-trip for chosen sample rows, not new speed measurement. In sample all capacities exact=greedy, selecting highest positive measured saving. All-or-none over eight prices is a *sample comparator*, not whole native policy, whose full snapshot inventory is larger and unpriced here.

| raw payload allowance B | stock all-or-none model ms | uniform first-fit model ms | exact = greedy model ms | raw bytes selected | combined priced payload B |
|---:|---:|---:|---:|---:|---:|
|0|0|0|0|0|284617|
|1048576|0|0.255|3.274|1048576|1205256|
|2097152|0|3.529|6.048|2097152|2125754|
|3145728|0|3.710|6.302|3145728|3169734|
|4194304|0|3.325|6.483|4194304|4213714|
|5242880|0|3.429|6.587|5242880|5257694|
|6291456|0|6.202|6.651|6291456|6301674|
|7340032|0|6.266|6.651|6291456|6301674|
|8388608|6.232|6.232|6.651|6291456|6301674|

At 2 MiB both selections are `columns/0/w_fb/u_syn`, `columns/1/w_fb/u_syn`; cumulative two positive terms capture ~91% of nominal max saving, but combined payload increases to ~2.03 MiB. Six positive terms selected at full sample budget. Independent adverse timing sensitivity (zlib observed cost ×(1−p), raw observed cost ×(1+p), **not CI**, no stochastic distribution assumed):
- p=5%: two items 5.225 ms, plus one eligibility at large cap gives 5.256 ms.
- p=10%: two items 4.401 ms, no further positive gains at large cap.
- p=20%: two items 2.755 ms; p=30%: 1.109 ms.
These are scenario calculations on the same recorded observations, not robust qualification. No selection advantage over simple positive benefit ranking on equal geometry. Full-size 16×1024, trained heterogeneous fields and native lifetime overlap remain unmeasured.

## 5. End-to-end bound and decision

Actual historical full-BPE warm medians (3 warm each, stocks bracket timing drift):
| arm | eval s | eval+receipt s | codec median ms | median measured codec fraction eval | median fraction eval+receipt |
|---|---:|---:|---:|---:|---:|
| stock full |1.614|7.259|83.221|5.15%|1.19%|
| stock2 full |1.774|7.499|80.889|5.55%|1.31%|
| existing raw full |1.559|7.236|0|0|0|

Codec fraction here median of paired per-eval fractions, not quotient of medians. Amdahl-style conditional elimination of **all instrumented** codec time while every other cost unchanged implies only ~5.15–5.55% eval time reduction at median and ~1.19–1.31% receipt-inclusive, below 10% gate. Not a physical upper bound of all potential improvements: stock micro timers omit tensor-view/copy, allocator/paging can change, raw clone costs and other overhead are not isolated, and larger geometry can shift fractions. Existing raw full arm earlier failed paired ≥10% + non-increasing RSS; full sample peak max 738.7 MiB vs 732.1 MiB stock (see original report), not a mixed measurement. Its per-trial warm median sample peaks are separate in receipt (raw 774537216B vs stocks ~762593280B/762658816B). Our 6.048 ms micro estimate must not be added to actual native reductions. 

**NO-GO production** at current evidence. Next if larger model/time budget available: instrument actual unique storage IDs (within single owner, not persisted as stable addresses), shape/capacity, field, layout, current content hash, capture generation/snapshot nonce, codec call counts and stage, pack/decode/clone/copy wall, all accompanying RSS/USS/scratch/liveness; collect repeated actual trained and fresh-owner separable calibration/held-out runs with same path. Avoid instrumentation overhead double-count. Use existing whole-raw and all-zlib baseline with fresh opt-in scope, rotate order, fixed physical windows, full 50k vocab, exact real rollback and current output/retention. Compare mixed simple greedy first, exact only if observed varied sizes and benefit worthwhile. Measure actual end-to-end cold/warm, paired ≥10% eval and receipt-inclusive if workflow claim, non-increasing peak RSS and exact native state/command semantics. Failed allocation, exposed alias, rebind, copied contexts, stale version but changed SHA, exception traceback retain, same-source old/new live images must be tested through actual export/load and native generation. Do not weaken SHA/durable backup/integrity or infer ready-to-ship from synthetic planner tests. 

## Reproduction and tests

`snapshot_selection.py` detached standard-library solver+simulated ledger; `test_snapshot_selection.py` covers brute-force oracle 70×8 heterogeneous synthetic items, negative benefit, zero/full, caps, integer bytes, stale epoch/context/version/content, strict source view aliases/noneligible aliases, duplicate identity and equal-digest distinct identity, atomic admission, overlapping storage and retained refs, lifetime caps, owner expiration. `analyze_receipts.py` verifies original published archive and performs deterministic cost-only replay. `receipt_analysis.json` includes the 16 raw paired micro rows (actual micro packet stats) and available full-eval aggregate fields, all capacities and sensitivity; SHA256 `e8d90e4785606532ead2f75a1d4c0fae81d6cc578d8a2131a62682e416eb2ba4`. `TESTS.txt`: 14/14 passed, 0.018 s on cloud CPU. No whole repo, native export/load, runtime weakref, GPU or new heavy tests run in this task.

From this directory:
```sh
python -m unittest -v test_snapshot_selection.py
curl -fL 'https://raw.githubusercontent.com/GitMaxer/lane1beta/5d2774dd99677c881d367152a816d39e40c0d6fb/reports/research/native_snapshot_codec_tournament/receipts.tar.gz' -o /tmp/lane-historical-codec.tar.gz
python analyze_receipts.py /tmp/lane-historical-codec.tar.gz > /tmp/selection-replay.json
cmp receipt_analysis.json /tmp/selection-replay.json
```
Original public historical receipt is pinned by archive/member byte SHA and not duplicated here. No dependency or runtime activation.

