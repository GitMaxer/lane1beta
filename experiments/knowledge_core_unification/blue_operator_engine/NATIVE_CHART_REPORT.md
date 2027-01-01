# BLUE — Physical response geometry: отказ от обратимого latent chart

## Вопрос

Математически обучаемый общий unitary chart показал сильный результат на синтетической скрытой 2D геометрии. Но существует ли такая геометрия в **реальном** фиксированном состоянии организма, если наблюдать физический отклик, а не вновь преобразовывать исходный вектор? Этот независимый тест не пытается любой ценой квалифицировать chart.

## Протокол

Два свежих disposable владельца Flat seed 13217 и 13219. HMT14 Integrated blob 644ca0a5cdceb30d2744518e03688272de9d9a60; Flat blob 7d4d69a8e5e44d7882ed2fc177b017af73b5f449. CPU, torch 2.9.1+cpu, 1 поток, 2×128 coincidence, fullwindow_bank. Точное состояние overlay проверено по git blob SHA. Нативное обучение не запускалось; это **свежие необученные** фиксированные состояния, не заключение обо всех возможных подготовленных состояниях. Словарь/декодер не запрашивали, целевых token IDs нет.

На владельца 48 FIT, 32 CAL, 32 HELD =112 ordered triples реальных канонических и BPE-reversible однокомпонентных токенов. Три роли × шесть независимых токенов для каждого split, всего54 реальные BPE identities, непересекающиеся даже между FIT/CAL/HELD. 0 общих BPE IDs между владельцами. Не формулируется лингвистическая гипотеза о случайно составленных тройках; это измерительный source panel. Все actual cue векторы реального compute_stimulus_vec64, L2 norm нормирован перед подачей. Packed interleaved Re/Im использует ровно 64 вещественные координаты.

- Base, A, B, C, AB, BA — по одному реальному fixed 4-tick window для каждой тройки. A — поэлементная фаза ±θ; B/C — различные role-local парные комплексные rotations. T=cosθI+sinθJ, Jᴴ=−J, J²=−I, θ=arcsin(.22)=.22181447 rad, norm и угол одинаковы для всех входов A/B/C. AB/BA — физически подан **готовый составной cue**, а не два последовательных физиологических окна. Оба имеют два геометрических преобразования и одинаковый итоговый угол на каждом source (max AB-vs-BA angle delta <8e−9 rad). Входной FP32 Gram distortion ≤1.69e−8 на HELD относительно base. Фактические input, router provenance и clocks сохранены.
- life.present(...plastic_override=False, hippocampal_learning_override=False, token_event_at_start=True, fixed dwell, no retries/early stop) внутри штатного strict_content evaluation_context. Он подавляет обучаемые intrinsic plasticity и routing-homeostasis buffers, а не отключает физиологию, recurrent state, short-term effective conductance или химию. Не сравниваем динамический u_syn как постоянный W.
- Каждый source/arm начинается с одинакового сохраненного native language dynamic state с include_synapse_matrices=True; digest включая RNG проверен после **каждой** обратной загрузки. Дополнительный полный runtime SHA audit после периодических restores и replays подтверждает equivalence dynamic vs full restore, не утверждается, что полный SHA пересчитан перед каждым окном. Weight audits: 27 названных dynamic terminal W/gain tensors перед/после каждого окна; 82 named full W/gain tensors проверены на периодических окнах побайтно. Штатный strict outer evaluation guard и полный runtime SHA совпали после всей работы; никаких изменений владельцев не зафиксировано после rollback.
- Измеряем actual complete ZoneEventFrame.mesh_activity [1,128] каждого из четырёх тиков, final source метки, per-zone spike counts, химические snapshot и router_input receipt. Full temporal Mesh response = 512 вещественных чисел. Для общего chart отдельно фиксированная orthonormal 512→64 проекция (одна и та же seed1320001, независимая от данных/целей/оценки; exact matrix SHA). Это **не** нативный Mesh64 интерфейс и не raw cue: отдельно анализируем полный физический ответ и проверяем rank до и после. L5 deep-layer native [1,43] также сохраняем; Flat использует adaptive_avg_pool1d(...,64) и normalize. Измеряем этот существующий pooled64 и normalized64 как вспомогательный feedback signal, не подмену решающему Mesh.
- Обучаемо проверяется на pairs of *observed native responses*: baseline response→actual transformed response A/B/C в FIT, CAL qualification и HELD prediction held responses, включая physically measured AB/BA. Сильные контрольные варианты: identity, FIT pooled mean, fixed input T на response coordinates (контроль, не архитектурное утверждение), dense complex unitary, dense real orthogonal, unconstrained ridge и unknown monomial. Неквалифицированный dense SVD показывает только диагностический raw best fit, не считается разрешенным оператором. Не выбираем PCA или сокращенный chart по HELD.

### Ledger

| Seed | Native ticks | Windows | source triples | dynamic SHA restores | full SHA checks | dynamic W audits | full W audits | baseline replay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 13217 | 2712 | 678 | 112 | 679 | 36 | 678 | 35 | 6/6 exact |
| 13219 | 2712 | 678 | 112 | 679 | 36 | 678 | 35 | 6/6 exact |
| Total | **5424** | **1356** | **224** | **1358** | **72** | **1356** | **70** | **12/12** |

Два дополнительных outer full SHA rollback verified. Каждое принципиальное окно (1344) имело хотя бы один настоящий zonal final-source event; не каждый из 4 тиков eventful. 12 повторных stock-window добавляют48 тиков, включенных в ledger; replay Mesh trace, raw L5 и zone spike hashes побитово совпадают. Медиана 4-tick full-window около34.5–35.1 ms, порядка8.6–8.8 ms/тик; это не overhead chart, поскольку chart не допущен к исполнению.

## Центральный результат: сильный отрицательный ответ

В обоих владельцах и всех трех physical response representations shared latent unitary chart не квалифицируется: **6/6 raw rank_refused и 6/6 FIT-centered rank_refused**. Dense complex Procrustes A/B/C также rank_refused (18/18 across 3 views ×3 operators ×2 owners), мономиальный selector ambiguous (18/18). Не стоит подбирать меньшую размерность по этому отрицательному испытанию или выдавать unqualified dense SVD за native operator.

Numerical rank с порогом 1e−7 от top singular value:

| Response baseline | seed13217 FIT/CAL/HELD | seed13219 FIT/CAL/HELD |
|---|---|---|
| Full actual Mesh (512 real) | 18/19/15 | 17/13/15 |
| Projected Mesh (32 complex, exactly64 real) | 18/19/15 | 17/13/15 |
| Native pooled L5 (32 complex) | 5/5/5 | 3/2/2 |
| Native normalized L5 (32 complex) | 5/5/5 | 3/2/2 |

Full Mesh across all112 rows rank20/18; projected64 также20/18. Значит наблюдаемая низкоранговость **не** объясняется выбранным 512→64 projection: исходный физический response уже low rank. Проекция не изометрия для произвольных данных: retained mean squared norm 10.865%/9.352%, isotropic-rescaled centered Gram distortion .2244/.1624; этот эффект раскрыт отдельно. Нормированные L5 численно коллапсируют еще сильнее. Не предполагается, что другие источники или обученные состояния обязательно столь же вырождены.

### Raw Gram скрывает межисточниковое различие

У HELD base projected Mesh FIT-mean-centered source variation составляет лишь .02848 и .02413 от полного raw norm (соответственно 2.85% и 2.41%). У полного raw Mesh эти доли .02625/.02111. Native normalized L5 variation .04676/.001479 (на втором владельце почти постоянный ответ).

| Owner | A/B/C raw full Mesh Gram relative distortion | A/B/C centered actual full Mesh Gram distortion |
|---|---|---|
| 13217 | .00238 / .00253 / .00195 | .52485 / .51493 / .50613 |
| 13219 | .00185 / .00156 / .00229 | .51075 / .68224 / .67052 |

Это важно: raw Gram говорит «почти изометрия», потому что доминирует общий response, а Gram различающей части существенно искажается. То же независимо видно на projected Mesh: raw .00126/.00198/.00132 и .00326/.00329/.00407, но centered .54817/.58600/.55696 и .52888/.70703/.65431. FIT-mean subtraction — отдельный диагностический анализ (means только FIT), не предложение удалить native common mode и не доказательство преобразования.

Dense fit также проигрывает простой identity на actual projected Mesh во всех6 одиночных HELD переходах:

| Owner | Operation | raw identity / unqualified dense complex error | variation-scaled identity / dense complex / dense real / ridge |
|---|---|---|---|
| 13217 | A | .01412 / .01731 | .5074 / .6218 / .6306 / .7048 |
| 13217 | B | .01549 / .01764 | .5444 / .6199 / .6325 / .7074 |
| 13217 | C | .01485 / .01749 | .5128 / .6040 / .6117 / .7070 |
| 13219 | A | .01103 / .01403 | .4803 / .6109 / .6139 / .7923 |
| 13219 | B | .01120 / .01748 | .4628 / .7226 / .7385 / .7764 |
| 13219 | C | .01392 / .01441 | .5862 / .6070 / .6073 / .7199 |

Variation-scaled denominator = ||real held transformed response − FIT mean of same transformed arm||. Pooled mean (=1 in this metric) и fixed-input-operator controls сохранены полностью; последний даёт variation error ~7.7–9 для A/B/C physical Mesh. В L5 некоторые диагностические dense/ridge показатели немного лучше identity, но низкий ранг и независимый gate остаются fatal; не переносить этот частный вспомогательный результат на Mesh.

### Тем не менее AB и BA различимы физически

На обоих seed 32/32 held пар AB/BA отличаются в полном physical Mesh response. Relative raw response separation .007069/.005057 (0.707%/.506% полного response), variation-normalized .28570/.26909 (28.6%/26.9% distinguishing signal). В projected Mesh .006732/.005857 raw и .25265/.27434 variation-normalized. Input relative AB/BA separation .05699/.07134 с одинаковым norm/dose и тиками. Это непосредственно измеренная sensitivity физического отклика к порядку преобразований входного вектора; **не** воспроизведение последовательного физиологического operator path и не квалификация обученного реляционного знания. Unqualified dense AB/BA composition тоже хуже identity на HELD Mesh (variation error seed13217 .761/.745 vs .654/.625; seed13219 .814/.839 vs .684/.744). Нативная реакция не является автоматически изоморфной группе входных операторов.

## Вывод и следующий gate

Отделить reversible HKB/операторное пространство, где обратимость математически допустима, от **native physical observation/readout**, который может быть сжимающим, низкоранговым, нелинейным и зависящим от состояния. Переносить synthetic chart как точный физический оператор нельзя. Это отрицательный результат для двух конкретных свежих owner snapshots и выбранных доз/источников, не общая теорема о невозможности более богатого нативного readout. Следующий физический вопрос — какие состояния/обучения/сигналы на HKB↔Cortex/Mesh создают достоверный source-dependent контраст и самостоятельное пространство знания без вмешательства в правильный токен. Уточнить границы низкоранговой геометрии на обученных и независимо наблюдаемых состояниях прежде чем повторно проверять общий unitary chart. Удалять raw common mode без теста опасно; выше только centered диагностическая метрика.

## Воспроизводимость / receipts

Отдельный diagnostic code: native_chart_probe.py, test_native_chart_probe.py. 5/5 контрактных unit tests pass; actual ticks только основным run. Обязательно точный HMT14 overlay впереди checkout в PYTHONPATH и рабочий каталог **вне checkout**, чтобы не подхватить более старый integrated.py. Вызов:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="<HMT14 overlay>:<dependencies>:<checkout>" python -m experiments.knowledge_core_unification.blue_operator_engine.native_chart_probe --seed 13217 --assets "<verified GPT2 assets>" --out native_chart_evidence_13217.json

Повторить с seed13219. Никаких управляемых ответов/labels. Все physical per-source/arm observations, включая полные Mesh кадры, source/time attribution, raw router input, chemistry, weights/rollback guards, projection seed+SHA и analysis arrays сохранены. Для транспортировки точные массивы кодируются dtype+shape+base64, frame Mesh хранится как точный slice единственного temporal array, а не дублированный текст. Декодирование typed representation сверяется с raw JSON по логическим данным; packed stream и каждый transport shard проверены SHA-256, canonical decoded payload SHA в per-owner manifest. Shards ≤600 KiB, части одного xz потока (не независимые архивы). Реконструкция проверена обоих владельцев:

    python -m experiments.knowledge_core_unification.blue_operator_engine.native_chart_probe --rebuild-manifest native_chart_evidence_13217_manifest.json --out rebuilt_13217.json
    python -m experiments.knowledge_core_unification.blue_operator_engine.native_chart_probe --rebuild-manifest native_chart_evidence_13219_manifest.json --out rebuilt_13219.json

При необходимости повторить исключительно численный анализ rebuilt JSON:

    python -m experiments.knowledge_core_unification.blue_operator_engine.native_chart_probe --reanalyze --out rebuilt_13217.json

Это не создаёт физические такты. Summary: native_chart_evidence_summary.json. Большие локальные монолитные raw/packed файлы не нужны для реконструкции из GitHub shards, но сохранены в исходной рабочей среде.
