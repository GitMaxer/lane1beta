# Извлечение из уже квалифицированной M без повторного чтения всех источников

**Идея:** нынешняя `BodyInterface.propose` и `CompactGate.propose` проверяют `factual()` каждому кандидату на каждом чтении, хотя текущая complete issuance уже независимо проверила весь инвентарь источника и точные декодированные поля страницы. Не заменяем эту строгую выдачу. Detached `Session` привязывается только к точному доверенному in-process Gate/CompactGate, фиксирует source epoch/directory, exact generation, issued page and source-root identity, все page pins и полный инвентарь descriptors. На запросе декодирует именно текущую проверенную геометрию M, не делает flat source substitution. Все допустимые competitors оцениваются, даже при top_k=1; хранится bounded максимум max(top_k,2) на route для настоящего margin/tie. Factual source proofs читаются заново только для точных отображаемых кандидатов (не больше top_k, share между routes), сопоставляются с их slot proof и декодированным полем. Нет сохранённого массива decoded fields или второй M. Целиком проверяется актуальность `Issued` до/после; любая новая epoch, подмена page pin, stale/pending, чужой body или source guard отказывает. Не принимается чужой result/query certificate. Это оптимизация доверенного локального процесса, не криптографическое доказательство полноты, не защита от произвольной malicious Python reflection и не ослабление проверки на этапе выдачи M.

Вариант v2 удаляет только дублирование полного хеширования: `Issued.current()` уже проверяет актуальный источник и пересчитывает точное содержимое всей M; дополнительный вычисленный page hash и второй вызов `state()` не нужны при retained exact issued identity, generation, epoch, directory и unchanged original page-pin references. Это не кеш boolean или проверка только epoch. Оба края каждого запроса по-прежнему проверяют всю current generation. В отдельном свежем cohort explicit `max_pages=256` позволяет сильнейшему flat control не упираться случайно в 64-page default из первой панели.

6/6 first tests +3/3 additional v2: byte-exact results across five carriers and policies incl uncertainty/budget; omitted or hidden competitor always scored, top1 collision refuses despite one displayed hit; source-only epoch invalidates even same M/directory; live displayed proof recheck blocks forged fact; changed pin/content byte and unmanaged owner mutation fail; pending refuses, no old M. Source complete issuance prior tests remain mandatory. No enabled runtime/default.

## Independent held results
First 3 independent 24/48/72-source worlds ×4 codecs ×4 actual phases (acquire, revision, revoke), **2160/2160 full ProposalFrame bytes** exact against original. Source factual calls 78,372→15,814 (−79.8%) while every eligible candidate scored. Per-route top-k+runner retained, no source field fallback. Runtime comparison is CPU query time only, issuance/build costs shared and excluded, one-time setup separately measured. At 72 flat many default64 pages budget refusals; do not infer relative latency from that unmatched workload.

| Corpus/codec | Baseline source reads→issued | Issued/baseline query-time | Setup median ms |
|---|---:|---:|---:|
| 24 stock | 3609→1354 | 0.907 | 0.63 |
| 24 hybrid | 3609→1354 | 0.934 | 1.23 |
| 24 compact | 3609→1351 | 0.908 | 1.34 |
| 24 flat | 3609→1354 | 0.790 | 2.07 |
| 48 stock | 7233→1399 | 0.858 | 1.03 |
| 48 hybrid | 7233→1399 | 0.894 | 1.69 |
| 48 compact | 7233→1398 | 0.890 | 2.19 |
| 48 flat | 7233→1399 | 0.695 | 3.25 |
| 72 stock | 10536→1461 | 0.852 | 2.07 |
| 72 hybrid | 10536→1461 | 0.890 | 3.22 |
| 72 compact | 10536→1464 | 0.906 | 3.47 |
| 72 flat | 3396→420 | 0.986 | 4.81 |

New 2 independent fresh 36/72 worlds (different seeds from v1), explicit cap256, same single immutable M per arm, 4 actual source lifecycle phases, interleaved calls, **1440/1440 byte-exact same frames base/v1/v2**, all requests within cap.

| Corpus/codec | v1/baseline total | v2/baseline total | Median base/v1/v2 ms |
|---|---:|---:|---:|
| 36 stock | 0.864 | 0.853 | 28.45 / 24.67 / 24.12 |
| 36 hybrid | 0.881 | 0.841 | 33.84 / 29.65 / 29.29 |
| 36 compact | 0.882 | 0.816 | 33.55 / 29.22 / 27.21 |
| 36 flat | 0.699 | 0.566 | 13.89 / 9.17 / 7.67 |
| 72 stock | 0.853 | 0.835 | 46.22 / 41.30 / 38.87 |
| 72 hybrid | 0.863 | 0.846 | 58.14 / 50.30 / 48.90 |
| 72 compact | 0.875 | 0.843 | 68.17 / 57.83 / 55.04 |
| 72 flat | 0.666 | 0.551 | 22.83 / 14.96 / 12.09 |

**Disposition:** v2 improves geometric query time by ~15–18%, source reads substantially reduced; packed flat benefits even more and remains strongest exact address speed control. No claim HKB geometry beats flat. Traced individual peak allocations captured in JSON, not global RSS. No native/GPU tests. Reproduce from root: `OPENBLAS_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.purple_hkb_issued_search_jan01.test_session experiments.knowledge_core_unification.purple_hkb_issued_search_jan01.test_v2`; `python -m experiments.knowledge_core_unification.purple_hkb_issued_search_jan01.benchmark` and `python -m experiments.knowledge_core_unification.purple_hkb_issued_search_jan01.benchmark_v2`.
