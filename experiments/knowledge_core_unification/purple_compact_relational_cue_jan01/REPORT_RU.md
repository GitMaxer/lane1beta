# PURPLE Wave17 — relational cue retrieval and direct geometric screening

**Научный результат:** устойчивость к общему сдвигу входного представления существенно улучшается относительной контрастной метрикой, но не уникальна для распределённого носителя: packed-flat с теми же данными имеет полное численное совпадение. Строгий direct Walsh screen может сертифицированно отсеивать конкурентов без полной декодировки; однако в проверенных бюджетах его overhead выше даже самого сильного mask-only flat baseline. Никакого default/runtime внедрения.

## Контракт

Actual source receipts через KnowledgeBody/Atlas, два независимых свидетеля, sole compact M с обязательной проверкой полного descriptor inventory, source epoch/root и M generation. Cue — не факт, не свидетельство и не изменение M. Адрес цели не передаётся модели. Запрос содержит scope, от одного до восьми возможных context, время, предикат, направление роли и неполное/зашумлённое поле. Все допустимые конкуренты определяются из source-complete directory. Exact score computed only from independently decoded M; owner ledger confirms source fields, never supplies replacement values. All outputs `execution_permitted=False`.

## Механизм

Для facet-пересечения вектор различий d включает [level/63, simplex p]. Common baseline scalar ordinal L1, exact nearest triangle/ordinal, absolute Huber. Relative — robust median centering d по совместно наблюдаемым именованным facets и Huber на d−median(d), штраф отсутствующих facets. Это относительный геометрический контраст, инвариантный к общему сдвигу координат без [0,1] clipping; не доказательство универсальной идентификации или high-order semantic structure. Blend=0.45 absolute+0.55 relative, фиксирован заранее. Общий policy min overlap3, coverage≥0.5. Все метрики одинаковы для exact packed-flat и actual mixed256/512 HKB.

FIT seed23101/23103: separate source worlds, 80 positive+48 negative; CAL23111/23113 disjoint same totals, one shifted. Frozen maximum score/margin selected by grid for each metric to maximize correct coverage with zero *observed* calibration false admissions. FIT post-hoc check retained for falsification; not used to select held parameters. CAL results scalar48, nearest54, Huber57, relative78, blend75 correct, zero observed false. FIT scalar48+3 wrong; nearest57+1 absent; Huber60+1 absent; relative69+2 absent; blend68+1 absent. This is finite-sample calibration, **not** a probability guarantee. In particular, zero observed false in CAL did not generalize to all other worlds.

Four held independent owners, 23121 mixed64,23123 sparse64 shifted,23127 dense64 shifted,23129 mixed96 shifted. Each 96 requests, target labels remain evaluation-only. Equal fixed source+M cap, same modeled max2 MiB for geo planner/cache, no additional semantic index or retained field cache. Exact duplicate, absent independently sampled fact, wrong orientation and partial query are explicit controls. Shifted cues change common ordinal offset, simplex drift and noise; source files untouched. Relative score can still confuse a novel absent pattern with a known one.

| Metric | Correct / 240 target | Wrong known | False absent/tie/wrong-role /144 | Observed selection risk |
|---|---:|---:|---:|---:|
| scalar ordinal |140|2|0|1.41% (2/142)|
| exact nearest |160|0|0|0/160|
| Huber absolute |165|0|0|0/165|
| relative |219|0|1|0.455% (1/220)|
| blend |212|0|1|0.469% (1/213)|

| Positive cue family | nearest /48 | Huber /48 | relative /48 |
|---|---:|---:|---:|
| clean |48|48|48|
| noise |48|47|46|
| common offset |14|17|48|
| offset + outlier |4|7|38|
| partial |46|46|39|

Relative gains are deliberately nuisance-specific; partial cue loses 7/48 vs Huber, clean/noise not improved, absent false not admitted as fact. Offset nuisance is injected experimentally, not inferred biology. Strong flat same relative metric matches HKB in every selection exactly. All 11,676 eligible candidate scores checked, max numerical difference <4.46e−10. Eight actual source revision/revoke transactions (two per held) rechecked 1,892 further candidate scores with proof parity; invalidation of prior sessions and equal source ledgers confirmed. Widths 256/512 counts mixed64=4/8, sparse64=4/4, dense64=4/8,mixed96=4/12. Full 8-query batch aggregate times flat/geo 1111/1173,788/789,868/1079,1459/2204ms; geo bootstrap 3.1–4.9s vs flat227–415ms. Exact geo retained reachable heap higher in all joint panels; see actual isolated memory below.

## Real contribution from distributed geometry: direct score bound

`signal_bounds` accesses sole compact signal and geometry-only Walsh correlation. For normalized column j, z_j=A_jᵀM. All other simplex rows contribute interval extrema of their Gram coefficients; same-row sum-to-one yields upper/lower bounds for p_j, and ordinal direct anchors are exact. Bound mode treats levels as independent [0,1] coefficients. Conservative 1e−5 pad covers source numerical tolerance and floating error; guard rejects impossible envelope. No decoding source truth, no learned answer labels.

For relative loss use Huber convexity h(a)+h(b)≥2h((a−b)/2) over every pair of residual intervals, giving a conservative lower score bound regardless of the median shift. All eligible candidates remain present. Independent 64 queries per held world (different query seeds), 8,219 eligible candidate rows ×5 lower metrics; zero violations against exact source-pinned scores. Ideal pruning relative: mixed64 1,668/1,867; sparse64 2,021/2,403; dense64 1,331/1,397; mixed96 2,158/2,552, **including mask penalty**, not all gains attributable to geometry. Ideal incumbent known only for this diagnostic. It does not emit any selected candidate.

Then actual staged candidate-only read with exact verified reranking. All unknown candidate lower bounds must exceed the qualifying score + uniqueness guard before omission; uses complete source inventory and current source-complete issuance. Bounds are numerical, not statistical. A separate stronger flat/geo mask-all comparator groups all necessary reads in one batch; iterative mask comparator is retained but not treated as strongest. Initial staged guard used min(max_score,best+margin), then strengthened to keep competitors above max_score but within uniqueness margin. Final rerun uses min(max_score+margin,best+margin); tests cover multiple distinct thresholds. The prior stage results retained separately.

| World | Full flat ms | Strong flat mask-all ms | Geo mask-all ms | Direct geo ms | Geometry-only added pruning (mask-all vs direct exact decoded) |
|---|---:|---:|---:|---:|---:|
| mixed64 |720|281|396|1231|271→232|
| sparse64|746|306|369|1335|449→386|
| dense64|673|107|218|1173|65→65|
| mixed96|804|243|601|2032|322→276|

All 256 actual staged requests match stronger full exact flat candidate decisions in all 5 staged arms, including negatives and ambiguity; no false numerical skip. Statistical false retrieval may still exist in the frozen metric. Direct geometry gives some additional exact-decode reduction but large overhead; mask-only already explains most pruning. All source/geometry/cache bytes measured including 256 KiB direct pair cache deducted from factor budget. No benefit vs strongest packed-flat. Exact heap model does not include global code/BLAS allocator overhead; separate process RSS below. Shared CPU timing noisy, no performance claim based on overlapping ranges.

## Ограничения

These source-grounded synthetic owner experiments do not establish Ziwago autonomous/free answer/EOS, real-world semantic invariant identification, compositional multi-hop relation inference or biological equivalence. There is no new source authority, generated fact, runtime change, or suggested default. Promising continuation: calibrate a selective relation-vs-absolute metric based on independently observed nuisance evidence; preserve exact competitor and unknown controls, especially near-duplicate relative shapes and context/role alternatives. Candidate-only retrieval is not a fact. Direct screen should not be enabled without a much cheaper certified lower bound and robust matched flat comparison.

## Fresh-process actual memory and final regression

Independent seed23211, mixed64, common 1 MiB source+M cap, same 2 MiB maximum geometry allocation, 64 shifted cues. All three arms return exactly the same 41 candidate addresses/refusals. 1,691 eligible scores by source masks; geo direct reduces exact decoded count 110→100, no decision change. No retained decoded-source index.

| Arm | Warm reachable heap B | Warm RSS KiB | Warm traced peak B | Source+M wire B |
|---|---:|---:|---:|---:|
| flat mask-all |1,777,202|46,288|4,039,849|277,552|
| geo mask-all |3,570,305|56,760|9,205,394|282,774|
| geo signal |3,869,721|57,100|9,676,685|282,774|

Equal maximum budget, not equal realized use. Direct geometry uses +118% heap versus packed flat; no memory benefit in this panel. Actual RSS includes interpreter/allocator overhead; trace timing not used for performance comparison.

Final checks **138/138** (47.866s), incl 8 new source-contract/bounds/margin/retention tests. Repro: `python -m experiments.knowledge_core_unification.purple_compact_relational_cue_jan01.benchmark fit`, then benchmark 0–3; screen_panel 0–3; staged_panel 0–3; heap_panel flat_mask_all/geo_mask_all/geo_signal. Each with OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1. All raw output, frozen policy, prior staged control, source-safe code and summary are inspectable text.
