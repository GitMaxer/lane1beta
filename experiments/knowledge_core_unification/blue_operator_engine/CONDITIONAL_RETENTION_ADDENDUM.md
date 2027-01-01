# BLUE — условный inverse TensorSketch против дешёвого сохранения источника

## Главная поправка к интерпретации

В основном отчёте сравнивались **две реализации одного и того же условного inverse** (structured vs dense SVD/pinv). Это корректная проверка численного оператора, но не достаточное основание предпочесть inverse в архитектуре памяти. Дешёвый честный контроль: **forward sketch как раньше + прямой доступ к имеющемуся immutable C field**, либо сохранение отсутствующего точного source field при его первичном получении. Для существующего `KnowledgeFrame.h` роль с 16/24 FP64 координатами стоит дополнительно **0 numeric bytes**, O(1) own read-only view; если требуется отдельный snapshot, точные 128/192 B. Ошибка такого retrieval ровно ноль, нет rank/condition/noise assumptions, обратный решатель не нужен. Если источник уже получен, exact source retention предпочтительнее для восстановления его самого, а не для вычисления новых отношений в HKB.

Отдельный маленький CPU microbenchmark на архивном C h (detached, 7×20000 простых calls): known snapshot key lookup .027 μs, immutable NumPy view .073 μs, view of already stored raw bytes .237 μs, independent exact snapshot .280 μs, вычисление fresh `KnowledgeFrame.identity` ~1.15 μs. Это Python operation micro-timing с already known source/key, **не** latency поиска неизвестного source по всему HKB и не полный native tick. Ранее inverse hot ~50 μs на небольших полях, больше в large-width. Нельзя сравнивать прямой lookup готового факта с задачей восстановления ранее неизвестной связи — эти условия различны. Никаких новых solver panel runs или физических тактов в этом addendum.

## Полный численный учёт и break-even

Один `TensorSketch` ширины m хранит operator hashes/signs = 9(p+q) B для неизвестной роли размером p и known operand q; это общий forward cost. z занимает8m B. Если z требуется независимо, он **одинаков** в control и inverse, его можно исключить из marginal сравнения. Если z хранится только ради возврата x, его полная стоимость включается. Условный inverse также должен иметь точно тот же known y (8q B FP64 snapshot, если не доступен у caller), истинный domain certificate (известный support: 8r B сериализованных int64 indices; fitted subspace: 8pr B basis; unrestricted полное coordinate range можно создать из размера p без сохранения списка), fixed operator/source generation и prepared numeric state (FFT, projected addresses, factors). Existing implementation замораживает копию known operand и coordinate certificate даже когда они уже доступны в C. Мы не вычитаем эти фактически сохранённые bytes из prepared model; вычитаем только уже существующий общий forward operator hash bank.

Из receipt `payload_bytes`: `P = model_payload_bytes − 9(p+q)` — marginal retained prepared state на **одно точное** `(known factor, certificate, operator)`; содержит known copy, cert, solver arrays. Для N различных exact snapshots при shared prepared model и independently required z:

- exact source cache 8pN B; если все source values известного immutable h уже доступны, дополнительно 0;
- prepared recovery P B, ещё per-record lookup/provenance; strict break-even против dense snapshot `N > P/(8p)`. Для d distinct source byte-values с точным content dedup numeric cache cost 8pd, provenance каждого источника остаётся отдельной;
- если тот же support известен независимо, exact source representation требует только 8r B активных FP64 values на snapshot (support отдельно один раз, если нужно). То есть stricter break-even `N > P/(8r)`;
- если support меняется и producer действительно наблюдал x, можно сохранять exact sparse snapshot: min(ceil(p/8) bitmask +8k values, compact coordinate index width ×k +8k values) и отдельно cardinality/layout metadata. Это **не** подача hidden support в inverse, а хранение уже доступного source;
- если source является изначально authoritative coefficient-vector α с каноническим decoding, можно сохранить 8r B коэффициентов; вычисление α из arbitrary raw C посредством fitted U не обещает побитовой реконструкции raw h. Для последнего честный baseline остаётся полным FP64 source.

Численные bytes не включают Python контейнеры, allocator, HKB authority log. Иллюстративно для fingerprinted model registry добавляем128 B/model (три compact SHA256 + четыре uint64 words), отдельно source snapshot digest32 B/unique value и lookup reference8 B/record, если их ещё нет в общей схеме. Это **не измеренный RSS и не универсальный минимум**, пояснение layered costs: source snapshot IDs/owner+generation pins и per-record provenance необходимы и direct cache, и recovery; не удаляем factual identities, даже если можно разделить одинаковые numeric bytes. Metadata common to both can cancel. Model byte sharing ниже рассчитан оптимистично по exact math content; это ещё не полномочие переносить prepared cache между разными physical/source generations.

### Cold solver вместо retained модели

Если z уже нужен, y дан как **независимый query operand**, а правильный domain известно, можно построить модель on demand и не хранить P. Тогда persistent extra source bytes в лучшем случае 0, но каждый read оплачивает preparation/recover, uncertainty/refusal, и это conditional hypothesis, не exact snapshot. Если y/сертификат отсутствуют, необходимо их получить/хранить; для 24D x и 16D y один y snapshot128 B против x192 B, для 16D x и 24D y наоборот192 против128, без учёта support/cert. При уникальном на каждое событие known y/certificate shared prepared amortization отсутствует. Если z не был нужен самостоятельно, для реального m512 это4096 B/record против 128/192 B, то есть storing sketch solely to recover x проигрывает уже до учёта solver. Compression against uncompressed outer tensor — не compression against the original missing factor.

## Фактический результат на имеющемся C и binary receipts

Из существующих conditional unbinding receipts (no new native ticks): actual C raw unrestricted квалифицирован только в **21/252** width/hash conditions (одна map m512, seed14499); остальные231 отказ. Прямой source snapshot был доступен во всех252, его сохранение возвращает raw h точно. На квалифицированных21 frame records было **4 unique x values и6 unique known y**. Группы shared exact prepared y: размеры6,5,4,3,2,1. Для каждого: total model9920 B, common operator432 B, known192 B/cert192 B/solver9104 B, marginal prepared **9488 B**; break-even50 distinct dense snapshots/model,51 при иллюстративном registry metadata. Ни одна actual shared group не имеет более6 наблюдений, не говоря о distinct x.

| Actual C qualified group aggregate | Retained numeric bytes |
|---|---:|
| existing C raw field view |0 extra|
| retain x per 21 records |4032|
| retain exact 4 distinct x numeric values |768|
| retain 6 distinct y if missing, cold solver, unrestricted cert implicit |1152|
| six prepared recovery models, common hash bank excluded |56 928|
| same plus illustrative registry model metadata |57 696|
| independently required forward sketch z stream (21 ×4096, common if needed) |86 016|

Для dedup direct snapshot, если адресов ещё нет, иллюстративно 4×32 +21×8 =296 B metadata extra (total1064 B, всё ещё намного меньше prepared). Prepared groups likewise need references/authority; model bytes no source membership proof. Exact source retention error0; conditional errors on admitted raw tiny but FP and 231/252 unavailable. Fitted subspace raw all refused, detached projections recover only projected signal, **не** заменяют raw C snapshot. If source already accessible, direct view dominates all model storage and CPU; if unavailable but only known y retained, even dedup cold known storage in this archived panel >dedup original x.

Actual serialized binary sidecars: 128 binary coordinates per role; exact bitpack requires **16 B** per field, including silence, preserving every observed bit. Unrestricted and unknown-k4 inverse **0/80** available, 80/80 exact bit-retention possible. Five externally ORACLE-supported recoveries (1,2,37,1,37 active) have marginal prepared state 5168/5216/16976/5168/16976 B =49 504 B, versus 5 exact bitpacks80 B (and **all80** exact bitpacks1280 B). 80 z sketches alone327680 B. Here oracle support of binary input itself **is the exact source** (all active amplitudes are1), so preserving support/16B bitmask is strictly sufficient without any inverse. Compact coordinate indices need 1B each for width128 + record cardinality metadata; for dense support bitmask cheaper. Actual inverse model's oracle index list alone uses8r B in the current serialized contract; it is not free information. These are actual prior captures; no additional physical reading or inference executed.

## Existing synthetic panel / scale re-accounted, no rerun

Scale models p128,q64, 12 previously measured observations sharing schema: exact dense retain12×1024=12 288 B. Hash-distinct support r16/32 has known support, exact active values12×128/256=1536/3072 B. Previously structured cached model under declared cap 36/36 vs dense cached SVD refused33/36 — **still valid relative to dense inverse**, but direct snapshot is the much stronger alternative.

| Domain/width | Median marginal prepared B | Dense source break-even N (median/range) | Prepared wins vs dense snapshot at N=12 | Wins vs exact known-support values |
|---|---:|---:|---:|---:|
| support m512 |10320|10.5 (7–14)|3/6|0/6|
| support m1024 |14416|14.5 (11–18)|3/6|0/6|
| support m2048 |22608|22.5 (19–26)|0/6|0/6|
| subspace m512 |29748|29.5 (21–39)|0/6|not bitwise source coefficients|
| subspace m1024 |34880|34.5 (26–44)|0/6|same caveat|
| subspace m2048 |43348|42.5 (34–52)|0/6|same caveat|

For declared support, median break-even against active values rather than full dense x is55/79/127 records at widths512/1024/2048, ignoring illustrative metadata, much higher than observed shared12. At N=12, only six support models beat naïve dense snapshots; none beat exact active values. Existing scale `width2048` z alone16384 B, if retained solely for reconstruction far > source1024 B. FIT-style subspace cannot assume original raw data was generated in its stored coordinate basis.

Small existing panel: each qualified model has 9 measurements (3 underlying source vectors each at 3 noise levels). If compared to retaining naïve full vector per record, marginal model bytes lower in68/85 externally supported,32/48 FIT-subspace,36/36 sparse-unknown qualified models. But direct source stores original three distinct snapshots once instead of copies at each noise level: only30/85,4/48,35/36 respectively beat dense dedup bytes. Stronger source representation removes this claimed advantage: **0/85** supported models beat exact active-value snapshots (even without dedup), and sparse-unknown compact source retention only4/36 beats per-record but **0/36** beats exact dedup; median break-even34 distinct sparse source snapshots under that compact control. All these byte comparisons are optimistically conditional on successful inverse; refusals do not count as correct retrieval. Actual source retention bitwise error0, mathematical recovery only conditional, potentially noisy, and cannot prove external support/domain.

## What the useful unique niche actually is

Conditional unbinding is meaningful when the producer/source is **not accessible** to the querying component, and z exists independently (e.g. observed compressed relational object), a known operand is supplied/verified at query, and a declared restricted domain is independently established. In that case retaining the exact missing factor was never an available option for this reader; conditional inverse can give a proposal with explicit error bound/refusal, and structured solve can be a cheaper implementation than full pinv. This is different from retrieving an already observed `h` in C or storing its snapshot before compression. Even in the former case it recovers a factor consistent with an observed binding under stated assumptions; it does not invent an unknown relationship or assess HKB truth. If both raw factors are available, or if support oracle already determines binary source, use exact lookup/retention. If repeated query patterns really amortize P and extra metadata, choose structured versus dense by measured workload, not by sketch rank alone. Do not retain oversized solver state merely to reconstruct a small immutable available field.

Reproduce analytical audit (reads receipts, no inverse solver or physical rerun; only the small detached lookup microbench):

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=experiments/knowledge_core_unification/blue_operator_engine
# In a fresh checkout, reconstruct the four byte-split receipts first.
python -m experiments.knowledge_core_unification.blue_operator_engine.reconstruct_receipts "$D/conditional_unbinding_receipt_parts.json" --out "$D"
python -m experiments.knowledge_core_unification.blue_operator_engine.analyze_conditional_retention --folder "$D" --output /tmp/conditional-retention.json
```

`conditional_retention_evidence.json` includes original input compressed SHA, every accounted component and strict break-even, exact known/source content grouping, binary oracle accounting, all synthetic/scale cases and microbenchmark trial times. No model/core/branch modification. This is an analytical qualification/addendum to the existing inverse result, not a new native capability claim.
