# PURPLE Wave15 — bounded физическое восстановление единственного CompactM

## Решение

**Research-only. Не активировать default.** Добавлен отдельный exact byte/word/marked-bit repair и явное source-qualified semantic reissue из аутентифицированных уцелевших геометрических измерений. Для exact carrier repair сильный packed-flat с корректно зарезервированной GF parity **значительно лучше** геометрического носителя при равных добавленных bytes или равном общем payload budget. Это отрицательный контроль, не скрываем его. Существующая геометрическая структура всё же даёт условительную возможность восстановить содержание при крупных burst erasures, выходящих за собственную outer parity; это не доказывает превосходства над flat. Structured/layered average не проходит критерий универсальной замены. Native generation/EOS, GPU, физический организм не проверялись.

В актуальном research gate четыре независимых actual HKB owners прошли exact одну страницу (original M generation, source epoch/root сохранены) и explicit semantic reissue (новая M generation, тот же исходный ledger/epoch/root), затем действительные source revision/revoke. Особо важный отрицательный результат: одна source-free геометрическая гипотеза декодировалась формально, но не соответствовала complete source field. При replay **реальный RepairGate отказал**, оставил старый damaged M stale, не подставил эталонное содержимое из Atlas.

## Механизмы

### Exact outer bytes

`parity.py`: sealed page descriptor (owner namespace, slots/role/mask/proof, width, seed, geo, numeric codec, byte length, original seal), без исходного payload внутри descriptor. GF(257) Cauchy stripes поверх настоящего compact payload, включая compressed GCD/ZIP, direct ordinal prefix и codec headers. Символы 0..256 упакованы по 9 бит; data bytes 0..255. Marked byte/word erasures и известные bit positions консервативно расширяются до whole byte. Marked parity symbol erasure=-1; неповреждённые symbols проверяются. Решение exact finite-field, final original page seal обязательно совпадает для каждого участника группы; полный восстановленный parity hash также совпадает. Unknown bit flip/mixed unknown corruption/unknown parity symbol corruption не локализуются по источнику и **отклоняются**. Это known-erasure code + checksum, не обещание исправлять arbitrary unknown errors.

Contiguous против interleaved byte stripes. V1 минимальный stripe count по max192 data bytes мог искусственно ограничивать GF domain parity, особенно strong flat. Final V2 deterministic capacity-aware lane count также учитывает заявленный byte budget и max256 field points. Оба варианта сохранены; V2 проверен на новых независимых seeds и расширенном perturbation panel. Equal-added parity cap включает metadata+seal+packed parity, actual unused bytes показываются. Strong flat объединяет payloads всех исходных slots, проверяет каждый existing page seal, содержит те же exact fields, не oracle. Дополнительный `flat_equal_total` отдаёт flat все сэкономленные base-payload bytes в parity under **equal total reserved cap**. Это сильный контроль, не урезанная реализация.

### Authenticated numeric geometry

`structured.py`: действительный seekable FIXED32/RAW/FP32/RATIONAL numeric carrier (RATIONAL includes protected mode-width header). Original adaptive compressed GCD/ZIP и variable residual не являются seekable, structured не угадывает внутренности. Ordinal prefix/header protected GF parity and checksum; relation blocks full SHA-256 digests, digest blob and anchor parity hashes sealed. При любой marked byte erasure inside relation block весь этот блок считается unknown; все оставшиеся blocks аутентифицируются, mismatch = refuse. Данные в partially erased block не используются, даже если некоторые bytes выглядят нормальными. Это deliberately conservative tradeoff: random damage может удалить много blocks, contiguous burst — меньше.

Pure source-free full rank, original LIMIT, simplex tangent solve and residual from authenticated surviving relation rows; bound ordinal snap только в прежнем fixed tolerance<=1e-6 и subsequent exact ordinal field decode. Missing numeric words предсказываются и quantize в исходный seekable codec, authentic survivors остаются byte-identical. Original exact seal if possible → exact repair. Иначе полный decoded field candidate = **semantic_proposal** (не факт и не M authority), explicit source validation only afterward. Unmarked byte corruption in intact blocks/prefix refuses; discarded blocks никогда не становятся скрытым сигналом. Не используем source content для повторной кодировки. 

`layered.py` optional negative research: GF parity внутри authenticated numeric blocks, сначала пытается exact block recovery, затем структурное geometry solve только из аутентифицированных блоков. Added bytes matched. При 512D metadata budget не хватает для chosen strict block hashes/9-bit parity; отказ сохранён. При 256D результат хуже simpler structured, поэтому не интегрирован в gate.

### Explicit RepairGate, one sole CompactM

Enrollment только из текущего valid `CompactIssued`, без source capture. `RepairTicket` protected pin binds old issued identity, source epoch/root/seal, M generation/page index/original descriptor, sidecar header scope and byte cap. Sidecar contains redundancy, not duplicate original numeric payload, charged actual wire alongside M under hard combined cap. При повреждении target payload исходный M physically retained but stale. Repair validates ticket identity, source guard, original M header generation, complete directory index and source descriptors, all untouched page seals and pins. Simultaneous other-page corruption or omitted competitor index → refuse. Target reconstruction uses only damaged bytes + explicit redundancy input. **Only after reconstruction** existing `factual` + `Slot.from_facts` + exact `_same_field` validate every target slot vs live source, including ordinal, proof, mask, complete source directory. Invalid candidate refuses, no replacement using source values.

Explicit publication constructs a replacement page and CompactM, verify actual cap with ticket bytes still charged; exact repair keeps original M generation and epoch/root, but old issuance identity retired. Authenticated semantic proposal can install only with `allow_semantic=True`, exact full source verification, new M generation, same source epoch/root. Without explicit approval `semantic_candidate_only`, no M. Unknown/unauthenticated quantized measurements never installed by this API. After success ticket released, only one active CompactM, re-enrollment explicit. Legitimate source commit/revision/revoke invalidates ticket even if source-only newer epoch has same M generation. Source gate/default/runtime remain unchanged. No general multi-page repair: other damaged page refuses.

## Independent actual 256D/512D perturbation panels

V1 seeds22911/13/17/21/23/27, both widths, random mixed/one-hot actual source values. Final V2 seeds22931/33/37 random +22941/43/47 correlated one-hot actual source owners, same 256/512 width, sparse/mixed/dense groups, 12 matched pages/settings. Source slots acquired by actual HKB Atlas, both hybrid and bound actual adaptive CompactPage; strong flat same slots. Final adaptive modes `fixed32`10, `rational-gcd`12, `lossless-shuffle`2; **14/24 nonseekable**. Structured panel explicitly captures alternate FIXED32/RAW page from source at original enrollment (user authorized experiment), then tests damage, not pretending adaptive compressed body is repair-friendly. Base payload of that alternate can be larger: not a free codec substitution.

Per outer arm final: 84 known cases/page = 4 patterns random/burst/word/bit→byte ×7 counts4/16/64/128/256/512/768 ×3 trials (trial2 additionally marked parity symbol loss). In `bit` here random byte erasure as conservative worst-case known bit; independent actual bit-position panel below. Missing count capped by actual payload length (reported), so no illusion equal loss ratio. All arms matched absolute added byte cap; strong equal-total flat spends saving of base payload. 12 unknown-error adversaries/page: unmarked bit flip, known erasure+unmarked bit, corrupted parity. Outer repair success always exact original bytes and source-qualified fields, no partial authority.

| arm | V1 exact /720 | final exact /1008 | final unknown wrong /144 | final median/p95 ms |
|---|---:|---:|---:|---:|
| hybrid striped |684|759|0|1.425/6.590|
| hybrid contiguous |572|680|0|1.098/6.525|
| bound striped |675|649|0|1.058/5.335|
| bound contiguous |553|535|0|0.797/4.370|
| flat striped same added cap |640|851|0|1.815/9.153|
| flat contiguous same added cap |617|829|0|1.775/9.524|
| **flat striped equal total cap** |640|**1008**|0|3.735/19.207|

V1 parity lane capacity and smaller damage range differ; V1→V2 not a paired performance comparison. Final matched total reserved cap aggregate over12 groups: max geometry bound payload15857 + budget8036 =23893 bytes; strong flat payload3751 + budget20142 =23893, **same cap**. Actual bound extra8024→total23881 (12 unused), flat extra20142→total23893. Same-added cap8036 each: hybrid payload9473+extra8012=17485, bound15857+8024=23881, flat3751+8008=11759. Thus actual flat strongly wins even after counting base payload and metadata; not artificially charging less parity or restricting lane count. Timing is wall CPU, one-thread BLAS, repair excludes source validation (after candidate); actual gate timings below.

Marked actual bit positions control (fresh22961/63/67, 256/512): choose1/8/64/256/1024 bit positions and modify only those bits, conservatively mark affected bytes. 90 positive scenarios/arm. Geometry exact65/90, same-added flat78/90, equal-total flat **90/90**; 6 unknown bit flips/arm all refuse. Word/burst/partial sidecar erasure verified separately. Good representation geometry does not automatically imply robust compressed transport.

## Authenticated structured/quantized results

Each final hybrid/bound structured arm1260 known scenarios (random/burst/word/anchor/block ×7×3 ×12), 144 unknown corruption/arm. For bound prefix=0, anchor cases are clean control, not claimed ordinal erasure. Source qualified counts include exact and semantic proposals; an exact byte candidate always original seal. Semantic proposals counted only when full source fields match independently, not automatically installed.

| geometry | method | source qualified /1260 | exact payload /1260 |
|---|---|---:|---:|
| hybrid | structured |573|87|
| | same fixed-carrier outer parity |989|989|
| | strong flat same added cap |1178|1178|
| bound | structured |738|252|
| | same fixed-carrier outer parity |1002|1002|
| | strong flat same added cap |1207|1207|

Structured average **negative** due discarded partially damaged authenticated blocks; hybrid direct prefix remains vulnerable under large anchor loss. However for sufficiently large known burst512/768 bytes, geometry can retain exact source content beyond own outer parity (not necessarily exact original transport bytes):

| pattern | hybrid structured / geometric outer / flat (of72) | bound structured / geometric outer / flat (of72) |
|---|---|---|
| large random |0 /0 /52|0 /3 /58|
| large burst |18 /0 /50|19 /5 /58|
| large aligned block burst |49 /21 /53|49 /27 /61|
| large word |0 /0 /51|0 /4 /58|

Strong flat still better; conditional structured geometry is useful only when user wants real geometric carrier, not generic resilience claim. All unknown live-block corruption negative probes refused. Final hybrid semantic valid486, bound486; bound **one semantic proposal failed source validation** (correlated-skew512, word64). Replay in actual gate `source_reject.py`: after 5 fields matched, another did not. Gate returned `repair_refused`, old M stale and source epoch/root unchanged, no source substitution and no partial field. This is important evidence for keeping source gate mandatory. Exact/semantic source-qualified positive numbers above exclude this refused proposal.

Declared quantized measurement proposals (randomized rounding to bits30/28/26/24/20, erasure fractions0/.125/.25/.5, independent trials): 288/bit final; source-qualified **237/288,217/288,9/288,0/288,0/288** respectively. 26-bit rare passes on correlated states, not general threshold. These are **unauthenticated declared measurement-noise proposals**, never installed, even when source fields match. Unmarked actual payload bit/quantization error outside declared loss refuses. Distinguish semantic equivalence under known measurement model from transport original bytes and actual issuance.

Layered hybrid block parity: fresh seeds22951/53/57, 256 and512 widths. At exactly matched sidecar budget all three 512 cases refuse layer metadata (actual cap), retain as negative. 256 aggregate source-qualified layered33/216 vs structured50/216 vs own outer161/216 vs flat216/216, 36 unknown corruption all refused. Full exact block parity before geometry is not enough to offset auth metadata/large discarded blocks under this budget. Do not integrate layered path into RepairGate.

## Actual sole-M publication / provenance

Four independent live HKB owners22981 skew256,22983 mixed256,22987 dense512,22989 dense512. `RepairGate` actual CompactM, adaptive exact payload, marked byte+parity symbol erasure. Original target object physically damaged in controlled experiment; old issuance current false. Exact repair actual payload recovered from damaged bytes/sidecar, source validates, single new page identity, exact M generation/source epoch/root preserved. All untouched pages are identical objects; old `CompactIssued` object retired. Exact elapsed6.27/15.36/20.89/29.85ms including source gate, extra ticket+redundancy1077–1084B. Subsequently explicit enrolled RAW geometry source-verified in separate source-only epoch, one authenticated numeric block erased; `semantic_candidate_only` first, then explicit `allow_semantic=True` → new M generation, same source epoch/root, exact all fields. Semantic reissue11.05/22.66/30.30/59.90ms. No automated silent semantic substitution.

Each exact and semantic actual publication **148/148 positive+4/4 negative**, **40/40 route/competitor comparisons** status/address/support/proof/distance equivalent; exact generation/request hash preserved, semantic generation changes request identity. Source revision real two-witness update then source revoke: old enrolled ticket refuses, current source-qualified reads revision148/148+4 negatives, revoke144/144+8 negatives. Revoked address returns absent. Source-only epoch change same M digest also invalidates old ticket (focused unit). Hidden competitor index omission, corrupted second page, ticket metadata tamper, insufficient parity, cap enrollment refusal tested independently. No raw source fallback when physical M lost.

## RAM/CPU accounting

Independent actual gate processes sparse256 and dense512. Wire extra includes ticket record and packed redundancy plus header/seal. Reachable heap gate+single CompactM+source+existing planner, no raw M/pages. Structured experiments deliberately use RAW alternate carrier/source-only reissue, which drops original layout cache, so absolute heap across methods is **not equal starting architecture**, compare within each arm and separately measure actual wire. Trace peak after enrollment reset and actual repair (tracemalloc external allocator limitations). Instrumented time separate from untraced actual gate above.

| regime | method | prior heap bytes | protected heap | after heap | wire extra | repair trace peak bytes | instrumented repair ms |
|---|---|---:|---:|---:|---:|---:|---:|
| sparse | outer |2124445|2127460|2123970|1078|673622|51.9|
| sparse | structured |915693|919488|915334|1683|679315|52.7|
| dense | outer |2592938|2595908|2592555|1084|3477215|229.2|
| dense | structured |1988346|1992293|1988079|1844|3499161|290.3|

RSS after repair KiB44208/42544/53204/52664 respectively, one sole current M and zero raw pages/M. No RAM superiority claimed; actual temporary source proof/geometry arrays dominate over parity bytes. Enrollment refuses if durable combined cap cannot include sidecar; no cap expansion, ticket released after success. Absolute memory of semantic RAW compared with adaptive must include codec choice and previous planner state; actual equal-added transport comparisons above separately controlled.

## Tests / limitations / reproduction

125/125 focused combined tests, 12 new: exact byte+marked parity loss, unmarked corruption, atomic exact page replacement with generation preservation, other page corruption refusal, ticket cap/tamper, source epoch/revoke stale ticket, explicit semantic approval and source-free candidate, full packed-flat loss under strong parity, insufficient parity no source substitution, hidden competitor index corruption, layered authenticated repair. Actual held source-invalid semantic replay is additional negative. Test harness physically corrupts page bytes only in isolated research owners. Integrity assumes original sealed metadata/source guard and protected ticket pin; malicious arbitrary process-memory rewriting of all authority metadata is outside model. Hash-based authentication is cryptographic, not algebraic proof against arbitrary SHA collisions. Single-page gate deliberately refuses multiple corrupted pages; future multi-page recovery requires independent proof, not silently replacing facts. Native Ziwago free answer/EOS/GPU not evaluated. No runtime/default/main/multidimensional writes.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest experiments.knowledge_core_unification.purple_compact_robust_jan01.test_robust
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_robust_jan01.benchmark
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_robust_jan01.integration
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_robust_jan01.source_reject
```

Raw held V1/final, structured/quantization rows, layered negative, actual bit panel, integration results, source refusal, memory probes, prior code variants and summary are inspectable. Next promising stage is a bounded **repair-ticket lifecycle / explicit recovery after refusal** coordinated with source transaction gate and optional cross-page parity only if matched total byte controls justify; not default geometry parity or source-ledger reconstruction.
