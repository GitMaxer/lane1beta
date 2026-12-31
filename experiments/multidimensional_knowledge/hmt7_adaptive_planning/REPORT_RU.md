# HMT-7 — Closed-Loop Harmonic Trajectory Morphogenesis & Adaptive Resonant Planning

База: HMT-6, `4c31ff9311389f7347445a82d248fe5938c7ed03`, ветка `multidimensional`.
Статус: экспериментальная реализация, синтетический аудит выполнен. Положительное нативное обучение маршрута, его deployment и G3/T4 не квалифицированы.

## Инновация: обновление траектории на физическом такте

HMT-6 проверяет две заранее определённые дозы. HMT-7 использует HMT-6 Plan как исходную пару, но после первого решения заново рассчитывает поле HMT-2, локальные воздействия HMT-3, контекстное извлечение HMT-5 и выбор дальнейшей траектории. Два действия не складываются; первая плоскость исключена из повторного выбора.

Нативное окно строго равно одному физическому такту. Это начальное исследовательское ограничение: у нас есть реальные pre/post снимки химии и текущий frame, и мы не интерполируем неизвестные промежуточные события нескольких тактов. Вход — каноническая 64D проекция заранее известного зарегистрированного исходного токена и его реальный SDR (8×5 адресов). Это не нативный полный генеративный текстовый seam и не восстановление SDR из активности спайков.

После фактического первого решения:
1. Читаются актуальные runtime SHA, Mesh final-source delivery, clock, pre/post ATP/Ado и глобальная химия. Владелец и физический такт совпадают. Содержимое raw Mesh подтверждается действительным population_state.
2. Для каждой из восьми микрозон сопоставление её физической зоны даёт MISSING (не наблюдалась), SILENT (наблюдалась, но нет доставленного источника; не обязательно отсутствуют сырые спайки), ACTIVE (реальная финальная доставка). Канонический внешний SDR служит содержанием gated source. Невыставленный или недоставленный источник не объявляется активным.
3. Реальный переход HMT-2 за один такт использует pre-chemistry, новые измеренные tick/time и только заранее квалифицированные role transport modules, в которых произошла доставка. Имя нового источника связывает исходный source, exact frame, post-state SHA, токен, бин-адреса, post-chemistry и role evidence. Не переименовываем старую дозу в новую.
4. Выводятся реальные HMT-2 plane deltas из подтверждённого перехода. Для каждой занятой плоскости HMT-5 захватывается новая геометрия/химия/события/anchor, затем извлекается свежий gain через обычные геометрические/пороговые ограничения.
5. Если доступен сертифицированный маршрут HMT-7, выбор делается по его эмпирическому нижнему прогнозу; иначе certified mode воздерживается. Явный exploration mode может тестировать заранее выбранный ранг кандидата по локальному HMT-4 min_observed_gain (и норме при равенстве). Изменить ранг после наблюдения результата нельзя. Нет перехода от certified к exploration при неудаче.

Бюджет: до 8 свежих занятых плоскостей по умолчанию, до 64 immutable маршрутов, суммарная относительная норма доз не более 0.15. Дополнительно остаются индивидуальные лимиты HMT-4, пороговый gain, actual ATP/Ado/NE/ACh и guard FP32. При превышении числа кандидатов весь выбор отклоняется. Непредставимая на устройстве свежая доза прерывает опыт с точным rollback; нет retries/резервного выбора по удачному результату.

## Шесть ветвей, три окна (18 решений)

| Ветвь | Окно 1 | Окно 2 | Окно 3 |
|---|---|---|---|
| base | — | — | untouched |
| sham | — | — | untouched |
| first only | A | — | untouched |
| frozen | A | B исходного HMT-6 плана | untouched |
| adaptive | A | C из нового контекста | untouched |
| feedback only | — | Новый выбор из base history или abstain | untouched |

B — фиксированный контроль с повторной проверкой фактической химии, не выдаётся за свежий транспорт. Недопустимый B не исполняется; невозможность сравнения означает отказ в квалификации, а не победу C. Весь опыт target-free; метки задаются лишь для анализа марж. Третье окно получает одинаковый, нетронутый continuation cue, без дополнительного воздействия или сброса.

Если Y — маржа в третьем окне, три измеренных преимущества:
- adaptive minus frozen;
- adaptive minus first_only;
- adaptive minus feedback_only (контроль той же процедуры из истории без первого воздействия).

Требуются все три положительные, сохранение всех трёх марж относительно base в пределах retention slack, фактическое изменение второго действия против B и зависимость выбора/дозы от первого воздействия. Совпадающие физические префиксы, включая случаи abstention, проверяются на точное равенство всех окон, pre-dose SHA и химии. Sham обязан совпадать, хеши на границах смежных окон связаны, полные словари и cue фиксированы, физиологический clock непрерывен и native rollback точен. Также обязательна финальная доставка в зоне действующей дозы. Разрешены только локальные изменения источников/сырых counts в затронутых зонах при одинаковых active zones; изменение постороннего маршрута, eventless окно, чужой источник/контекст — отказ. Это измерение конечного эффекта целой feedback policy, не эксклюзивная локальная медиация и не доказательство долгосрочного мышления.

## Предиктивная память маршрутов

Маршрут привязан к двум исходным HMT-5 entries в выбранном порядке, новой entry, зарегистрированному исходному токену и каноническим адресам, role evidence и set modules, точному atlas SHA/owner/origin. Для каждого маршрута — два initial/fresh контекста, фактические три локальные пары, continuation, соответствие проекции, полный словарь. Fit-only minimax-medoid; максимум HMT-5 context distances и нормированного угла/лог-нормы локальных 2D и спроецированных 64D доз и continuation. Радиус fit extent + .01, максимум .10. Одна immutable область на route key, никакого тихого расширения, вытеснения, склейки или migration на новую версию атласа.

Маршрут только после независимых непересекающихся fit/held/protected/fresh опытов, симметричных контролей и более поздней реальной химии консолидации (awake, f_mod >0, доступность всех участвующих модулей). Held/fresh подтверждают три интервала fit ± .002 и область; protected — сохранение реакций. Fit width <= .025; после subtraction slack каждый lower должен остаться положительным. Ранжирование по минимуму трёх empirical lower, затем стоимости. Это эмпирическая нижняя граница известных опытов, не доверительный интервал и не измерение ATP. Старые сертификаты не изменяются; глобальная гарантия удержания при смене политики не доказана.

## Результаты синтетического аудита

Источник: `receipt.json`; 8 seed (4, 11, 19, 27, 42, 67, 103, 257).
- 16/16 сертифицированных маршрутов, 48/48 held/fresh трёхкомпонентных проверок.
- 8/8 выборов новой плоскости 3 вместо статической 2 и локально более сильной 0 (min observed local strength .04 против .05). Реально воспроизведённые синтетические HMT-2 переходы различались при наличии/отсутствии доставленного локального события.
- 8/8 свежих действий связаны с новым source_tick = initial+1, своим post-first SHA, и не являются переименованным B. В 8/8 no-first контролей не было кандидата.
- 8/8 поздних synthetic readbacks выбранного маршрута; max absolute prediction error по трём маржам 0.0007000000000000339.
- 8/8 неизменных исходных сертификатов после добавления второго, 8/8 checksum roundtrip.
- 88/88 неблагоприятных причинных контролей: 16 prefix mismatches (включая ложно изменённое abstention), по 8 fresh proof mismatch, frozen unavailable, no advantage, nonlocal event boundary, retention harm, selection mismatch, sham mismatch, unexpected impulse, unmatched chain.
- 32/32 отказа консолидации/выбора: 16 uncertified/out-of-region abstentions, 8 nonpositive fresh и 8 protected harm.
- Локальные HMT1–7: 74 теста, 67 PASS, 7 SKIP (PyTorch отсутствует). Дополнительно проверены MISSING vs SILENT, candidate budget, reversed seed key и отсутствие зависимости от first в unit contracts.

Здесь score law задана заранее, с seed-specific variation и малым независимым perturbation held/fresh. Это проверяет идентификацию и квалификацию по известной постановке; не доказательство самостоятельного обобщения или языкового качества.

## Реальный нативный CI

HMT-6: https://github.com/GitMaxer/lane1beta/actions/runs/53008095403 — 67 passed, 52 subtests passed in 14.42s, actual CPU PyTorch. Подтверждён controlled 24-decision native trace, strict rollback и empty-native-atlas discovery. Существующие независимые CI ещё красные по тем же причинам, что на HMT-4/5: https://github.com/GitMaxer/lane1beta/actions/runs/53008095430 (unreviewed CRITICALITY native runtime package/consumer bytes), https://github.com/GitMaxer/lane1beta/actions/runs/53008095405 (blue04-native-credit, source-margin-credit, purple-p27-wave4, blue-hardened-credit, blue-phase-credit); исторические проверки не ослаблены.

Новый HMT-7 CPU CI выполняет raw native probe из трёх реальных решений: controlled first impulse, чтение настоящей post-first chemistry and Mesh, новый HMT2 transition, безопасное abstention на пустом нативном атласе, нетронутое continuation, strict rollback. Полная 18-decision adaptive qualification с обученными нативными HMT5/HMT7 сертификатами ещё требует настоящих панелей опыта; положительный native graph не фабрикуется. Role ticket в controlled fixture — проверочный, не самостоятельное нативное обучение. HMT-2 source history и его роль предоставляются владельцем; SHA проверяет целостность/связность, а не криптографическое происхождение Python объектов.

## Воспроизведение

```bash
python -m pytest -q -rs tests/test_harmonic_microzones.py tests/test_adaptive_harmonic_morphogenesis.py tests/test_native_causal_resonance.py tests/test_threshold_harmonic_plasticity.py tests/test_contextual_harmonic_atlas.py tests/test_predictive_harmonic_composition.py tests/test_adaptive_harmonic_planning.py
python experiments/multidimensional_knowledge/hmt7_adaptive_planning/audit.py
```

HMT-7 не меняет defaults Flat, нативные веса или checkpoint schema. Работа — явная, bounded, disposable диагностика; требует реальной позитивной квалификации, затем G3/T4 и независимого измерения retention/compute/ATP перед production path.
