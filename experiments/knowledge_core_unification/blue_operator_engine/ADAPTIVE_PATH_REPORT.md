# BLUE — Adaptive Path Discovery: наблюдаемо подтверждаемая композиция

## Контракт

adaptive_path.py реализует ограниченный механизм открытия упорядоченных программ, а не только выбора фиксированного оператора. Исполнитель использует **реально обученную (detached) shared LatentChart** из предыдущего этапа: четыре произвольных noncommutative unitary оператора на общем скрытом pair-chart, оцененные из 64 FIT и 48 CAL независимых пар переходов для каждого оператора с шумом .05 (448 наблюдений acquisition, одинаковая предварительная цена для всех сравниваемых policy). Все банки квалифицированы. Цель среды определяется скрытым истинным банком и скрытым ordered program; кандидат выполняет свои actual learned chart compositions, среда возвращает лишь thresholded scalar success (relative error ≤.15). Желательная траектория, правильный оператор, целевые вектора и ошибки не доступны selector. Ошибки и exact hidden path выбранной программы хранятся отдельно в evaluation ledger, никогда не в observe. Это искусственная среда без нативных физических тактов, не доказательство способности организма самостоятельно мыслить.

- Depth cap 3; четыре оператора; полная библиотека 4+16+64=84 путей, включая повторы и разные AB/BA. Incremental начинает с4 roots, путь добавляется после реального scalar receipt (≤2 новых детей за один trigger, общий cap84). Terminal failure не указывает, какое ребро ошибочное: разрешено искательское расширение, не присваивается скрытая label. Дополнительная factor synthesis предлагает комбинации из **наблюденных** поддержанных факторов и длины; записаны sponsor ticket и причина admission.
- Контекст — наблюдаемые три binary поля, chemistry ATP/ADO задаёт max depth по atp/(1+ado), пороги .45/.8. Feedback budget разрешает только feasible depth. Здесь chemistry синтетически наблюдается, не реальная нейрохимия организма. Среда задаёт допустимую длину цели min(context requirement, chemistry cap), но истинная программа недоступна.
- У opaque decision ticket есть context, path, budget и id. Feedback приходит с delay 3 последующих решений (остаток доставляется в конце этапа); повторные/неизвестные receipt и несогласованная длина отвергаются. Pending ticket reserve уменьшает повторную exploration без присвоения ожидаемого reward.
- Terminal-only: один бинарный terminal scalar. Intermediate: отдельно реально наблюдаемый scalar каждой proper prefix плюс terminal, 1 единица бюджета за каждый scalar, даже если этап неверен. Все prefix states действительно вычисляются learned chart. Нельзя считать промежуточную информацию бесплатной.
- Общие baseline: flat UCB всех84 программ, random, equal-budget round-robin, sham (переворот первого context factor только на этапе credit assignment), exhaustive fixed-calibration по всем feasible программам. Экспозиция последнего явно больше, особенно с prefix feedback. Отдельная expensive confirmation variant повторно выполняет наиболее удачный calibration program, не видит hidden target; подтверждения доставляются непосредственно, это усиленный неравнобюджетный контроль.
- Selector ведет empirical terminal evidence по context/cap и bounded pooled factors; для intermediate mode использует только действительно наблюденные prefix evidence. Flat factor-aware и flat program-aware получают идентичную структуру наблюдения, что incremental; не приписываем feature advantage исключительно beam search.

### Два разных способа приобрести новую композицию

**Conditional edge** (factor) обновляется по scalar отдельного шага только при успехе предыдущего наблюдаемого prefix. Terminal success после всех наблюдаемых успешных prefixes допускает positive last-edge observation; terminal failure никогда не превращается в выдуманную отрицательную edge label. Для каждой позиции Bayesian comparison между global, каждым context factor и chemistry-cap model: Beta-Bernoulli predictive likelihood и posterior mixture. В новом контексте составить программу можно при достаточной observed edge support и successful-length support для всех позиций; иначе обычный UCB/fallback. Никаких предуказанных правильных factor assignments.

**Successful program template** (program) — другой, более слабый тип доказательства. Терминальный успех даёт целую наблюдённую работающую программу. Из её последовательности Bayesian categorical models учат вероятностное соответствие context factors и позиций успешных программ. Это не causal labels отдельных ребер: успешный составной путь может быть неоднозначен. Но композиционный template hypothesis способен переносить взаимосвязи даже в terminal-only среде. Неудачные программы не маркируют скрытые prefix states. Внимание: успех factoring закономерен только если факторная структура действительно существует.

**Retention guard** — direct exact-context verified path предпочтителен, когда в последних минимум двух, максимум трех наблюдённых terminal outcomes был успех. Одно новое наблюдённое поражение немедленно снимает license. Не замораживает будущие познания; защищает старый опыт от безусловной перезаписи cross-context prior.

## Независимое исследование

8 свежих seed 13309,13313,13327,13331,13337,13339,13367,13381 вне pilot. Два закона: hidden factorized (каждая позиция зависит от своего наблюдаемого фактора) и unstructured (случайная программа каждого контекста). A — 3 контекста, затем B — 3 иных; 2 HELD новых комбинации факторов. Evaluation: 4 независимых источника на каждый context×chemistry (A36/B36/HELD24 per seed, т.е. 288/288/192 aggregate). Та же старая A evaluation до/после B без learning feedback. 320 scalar observations в A +320 в B =640 на seed, 5120 aggregate для каждого equal-budget варианта. Intermediate режим получает примерно 2800–3000 terminal episodes aggregate, меньше 5120 terminal-only, но scalar units равны. Полная 17-policy матрица по обоим законам×двум modalities; all 8 seeds receipts. Все полученные HELD scalar successes в основном panel совпали с exact intended path — никаких найденных альтернативных случайных threshold successes.

### Factorized law, terminal-only

| Policy | A old after /288 | B new /288 | HELD /192 | feedback aggregate | mean admitted paths /84 |
|---|---:|---:|---:|---:|---:|
| incremental ordinary | 236 | 244 | 76 | 5120 | 84 |
| flat UCB | 228 | 232 | 68 | 5120 | 84 |
| round-robin | 224 | 236 | 64 | 5120 | 84 |
| random | 32 | 29 | 15 | 5120 | 84 |
| context sham | 28 | 8 | 0 | 5120 | 84 |
| incremental conditional edge | 260 | 252 | 64 | 5120 | 79.2 |
| incremental successful program | **288** | **288** | **192** | 5120 | **67.5** |
| flat successful program | **288** | **288** | **192** | 5120 | 84 |
| exhaustive fixed | 288 | 288 | 64 | 5184 | 84 |
| exhaustive program factor | 288 | 288 | 128 | 5184 | 84 |

192/192 transfer достижим с terminal-only **при правильной compositional hypothesis**: 64/192 успешных ответов относятся к программам, которые никогда не получили положительный terminal feedback при обучении (хотя программы были когда-то исследованы). Это контекстная переносимость новых комбинаций, не присвоение terminal-only скрытых prefix labels. Incremental successful program admitted avg67.5, 4 явных factor-synthesis admissions across seeds; flat program столь же точен и немного проще/быстрее. У conditional-edge в terminal-only нет независимых compound-edge labels, и он закономерно не получает такой gain. У exhaustive fixed, даже видящего все feasible программы для observed contexts, HELD результат плох без factorization. Extra exposure itself not sufficient for novel composition.

### Factorized law, separate intermediate feedback

| Policy | A old after /288 | B new /288 | HELD /192 | feedback aggregate | mean paths |
|---|---:|---:|---:|---:|---:|
| incremental ordinary | 280 | 284 | 68 | 5120 | 68 |
| flat ordinary | 260 | 284 | 64 | 5120 | 84 |
| incremental conditional edge | 288 | 288 | **192** | 5120 | 58.2 |
| flat conditional edge | 288 | 288 | **192** | 5120 | 84 |
| incremental successful program | 288 | 288 | **192** | 5120 | 55.8 |
| flat successful program | 288 | 288 | **192** | 5120 | 84 |
| incremental program+retention | 288 | 288 | **192** | 5120 | 55.8 |
| full calibration factor | 288 | 288 | 128 | 12864 | 84 |
| full calibration factor + confirmations | 288 | 288 | 192 | 13632 | 84 |

12,20,24,28,36 успешных HELD cases (incremental-edge, flat-edge, incremental-program, flat-program, incremental-program-guard) использовали **целиком новые программы, ранее ни разу не исполненные**, включая проверку, что путь не был ранее исполнен как промежуточный prefix. Все 64/192 longer held-program successes ранее не имели positive terminal reward. Это compositional transfer на learned synthetic operator bank. Program family выигрывает не от новой информации скрытых токенов, а от наблюдаемых успешных целых программ; edge family получает отдельно оплаченные stage observations. Incremental сохраняет меньшую изученную библиотеку, но по точности не превосходит flat, имеющий те же inductive features. Full confirmation более дорогой comparator достигает той же точности.

### Rejection test: unstructured context law

При отсутствии истинной factorization held перенос исчезает: terminal ordinary/conditional/program typically8–12/192, random25/192; intermediate conditional max20/192, program4–12/192, random25. Нельзя делать universal claim о factor composition. Eigen/chart inverse математически работает, но это не создает содержательную связь между произвольными контекстами. Known contexts активно обучаются; часть factor models при переносе prior на уже известный A портят прежнюю работу.

**Проверка retention причинно:** у unstructured intermediate unguarded incremental_factor и flat_factor before A288/288 → after212/288. Counterfactual replay toggle на **тех же** observed histories и том же learned bank, без нового feedback/обучения, с реальным повторным исполнением chart на тех же old held источниках: 288/288 after для обоих, 76 неправильных old choices исправлены в каждом. Program incremental/flat after264 →288/284 при том же guard. Для terminal unstructured incremental-factor 240→268 (before272), flat-factor256→280; program incr268→284. Guard не доказывает автономную синаптическую устойчивость — это локальное, revocable observed-program protection. Не решает unseen unstructured law. Раздельные обучаемые guard runs тоже дают хорошее удержание, но same-history toggle изолирует эффект от различий RNG.

## Дополнительный более строгий закон, уменьшенный бюджет

Основной закон при ctx2=0 ограничивает goal depth2; поэтому третий оператор не полностью идентифицируем по обоим значениям этого фактора. Отдельное испытание: full-depth factorized, каждый high-chemistry context требует 3 операции, все три фактора genuinely varied. 4 новых seed 13401,13411,13417,13421, только160 scalar observations A +160 B =320/seed (1280 aggregate). A/B144 cases, HELD96, по 32 каждого goal length.

| Policy | modality | old after /144 | new /144 | HELD /96 | depth1/2/3 /32 each | mean admitted |
|---|---|---:|---:|---:|---|---:|
| incremental | terminal | 112 |104|36|32/4/0|84|
| flat ordinary | terminal |112|92|44|32/12/0|84|
| incremental successful program | terminal |140|144|**96**|32/32/32|61|
| flat successful program | terminal |140|144|**96**|32/32/32|84|
| program+retention | terminal |**144**|144|**96**|32/32/32|60.5|
| incremental ordinary | intermediate |116|120|36|32/4/0|68|
| incremental conditional edge | intermediate |136|144|88|32/32/24|55|
| flat conditional edge | intermediate |128|144|96|32/32/32|84|
| incremental successful program | intermediate |136|144|**96**|32/32/32|57.5|
| program+retention | intermediate |140|144|**96**|32/32/32|54.5|

Learned model posterior mass for true three factors, incremental successful program terminal averaged 1.0/1.0/1.0 (post-hoc comparison, not supplied mapping); intermediate program1.0/1.0/.99, conditional-edge1.0/1.0/.307 (depth3 less evidence). 32/96 successful held full programs never previously had terminal reward. Four independent seeds confirm factorization can generalize complete unseen 3-step compositions, not only shorter paths. At equal scalar budget intermediate feedback is not automatically superior to terminal-only successful program factoring. Causal interpretation differs.

## Стоимость и ограничения

Main factorized terminal mean per seed: ordinary flat ~1,391,920 complex products, cache hits 3540/5120 aggregate; incremental program ~1,359,424 complex products, 4780/5120 hits; flat program ~1,359,264 and4792/5120. All executed endpoint operations charge full chart boundary (2048 products)+64 local map, plus exact local path fusion 128 products per additional operator on cache miss. Intermediate prefixes charged separately, so total run count equals feedback units; cached repeated program only avoids fusion, not dense boundary conversions. LRU cap16 compiled paths, peak 16,384 B, learned shared-bank parameters21,504 B. Python evidence containers overhead not quantified; receipt includes counts of terminal/prefix records and extra factor/length observations. Incremental library count decreases, but not a claim of lower total RAM or native speed.

Mean actual CPU policy choose+observe cost factorized terminal ordinary flat106 ms/640 feedback, incremental137 ms, incremental program349 ms, flat program211 ms; actual chart execution ~10–15 ms per run including local cache compilation (tiny vectors). Under intermediate, same overhead order. Extra factor reasoning costs CPU even if fewer paths considered. Strong controls charged additional feedback/operations. No native physical ticks or GPU energy conclusions, no proof small generic libraries will scale to thousands of operators. Actual budget cap is context/chemistry abstraction, not physiological ATP dynamics.

## Воспроизводимость

10/10 unit tests passed. Program-factor templates do not write causal prefix observations; terminal-only compound successes do not generate fake edge labels. Pending/double-ticket guards, max depth/feedback-budget, no unseen target passed, LRU parity, revocable retention tested.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.blue_operator_engine.test_adaptive_path -v
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_adaptive_path --seeds 13309 13313 13327 13331 13337 13339 13367 13381
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_adaptive_path --seeds 13401 13411 13417 13421 --budget 160 --laws factorized_full_depth --policies incremental flat round_robin random incremental_factor flat_factor incremental_program flat_program incremental_factor_guard incremental_program_guard --output adaptive_path_evidence_full_depth.json
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_adaptive_path --guard-source adaptive_path_evidence.json --output adaptive_path_evidence_guard_replay.json

Full per-seed JSON.xz receipts and canonical-digest manifests (adaptive_path_evidence_manifest.json / adaptive_path_evidence_full_depth_manifest.json) are losslessly reconstructable via CLI --rebuild-manifest manifest.json --output reconstructed.json. Both packed sets verified equivalent before publication. Summaries and separate same-trained replay receipt included; source bank seeds, all actual delayed scalar ledger choices, stage outcomes, extra exposures, admission reasons, cache costs, and negative cases retained. Next native study: actual delayed observation from HKB/Mesh and learned program composition in qualified knowledge representation; do not assume physical response chart is reversible (native probe separately refused).
