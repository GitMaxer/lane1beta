# BLUE — ASAP Foundation: консервативная ожидаемая полезность операций

Отдельный opt-in исследовательский модуль без изменения native runtime, HKB, GOA или декодера. Не повторяет предыдущий exact-quota controller `blue_causal_readout/paired_utility`: здесь **никогда не тратим бюджет исключительно для filling quota**, выбираем конкретный допустимый адрес и учитываем риск/ресурсы отдельно.

## Контракт

- Префикс наблюдения содержит диагностические признаки, предыдущие выполненные адреса; каждый кандидат — операция (6 типов), адрес, зона, наблюдаемая resonance/novelty/conflict и признак авторизации. Не допускается повтор адреса, неавторизованный/исчерпавший локальную энергию кандидат, выход за общий лимит двух дополнительных абстрактных операций. Никакого target, source ID или химии в fitted quality features.
- FIT: парные контрфактуальные outcomes из одинакового состояния. Quality = exact 2 content tokens + natural EOS, плюс 0.2 доли правильного непрерывного префикса; EOS без content не вознаграждается. Utility = разница quality минус 0.035 за дополнительную работу. Одно действие = одна условная единица, **не native tick / FLOP / Joule**. Химия допускает работу через energy cap и caution threshold, но не оценивает истинность.
- CAL-R: консервативная поправка expected value, отдельно по depth/operation/observed-confidence stratum. Остатки группируются по исходному query (не считаем все его альтернативные ветви независимыми), далее худшая mean residual - 1.28 SE из двух disjoint CAL-R sources, минимальная поддержка 20 query/source. Это эмпирический lower estimate, **не статистическая гарантия под domain shift**. Неизвестный bucket означает отказ.
- CAL-P: два других источника требуют independently сохранения simple относительно single, одинакового actual work, преимущества full exact + net над сильной fixed2 policy с тем же learned operation chooser. Не выбирать порог на HELD. Если gate не прошёл, зарегистрированная CAL-policy откатывается к single. Однако успешный CAL не равен production qualification.
- Inference обрабатывает один query и последовательность его волн до конца, не заглядывает в последующие запросы. После операции обновляется текущее наблюдение, бюджет, история. Fixed2 same-controller comparator выполняет не более одной дополнительной операции на каждом выбранном query, выбирая их в предзарегистрированном случайном порядке (без результата/target), до ровно реализованного adaptive cohort budget; unmatched refusals не скрываются. Random action comparator распределяет тот же budget. Fixed1/2/3 unrestricted — дополнительные ориентиры, не равный бюджет.

## Синтетическая панель

8 независимых миров, в каждом: FIT 2 sources ×80 cases, CAL-R 2×64, CAL-P 2×80, HELD 2×96 = 192. Итого 1536 HELD на условие. Номинальный, scrambled diagnostics, attenuated diagnostics, low energy — контрфактуальные варианты **тех же** HELD cases, не 6144 независимых примеров. Модель отдельно fitted на каждом мире. Simulator даёт некоторому скрытому lane полезность, допустимое наблюдение лишь коррелирует с ней, намеренно упрощённые синтетические noisy margins от игрушечной score state. Эти margins не предлагаются как промежуточный native decoder вызов, поскольку штатная архитектура делает одну итоговую проекцию. Теория: обучение expected marginal utility может отбирать полезное воздействие; не доказательство языка.

| Held regime | Diagnostic adaptive exact/work | Matched fixed exact/work | Matched random exact/work | Single exact/work |
|---|---:|---:|---:|---:|
| nominal | 977 / 1725 | 909 / 1725 | 861 / 1725 | 872 / 1536 |
| scrambled | 859 / 1743 | 864 / 1743 | 858 / 1743 | 872 / 1536 |
| attenuated | 884 / 1551 | 871 / 1551 | 870 / 1551 | 872 / 1536 |
| low energy | 937 / 1654 | 888 / 1654 | 871 / 1654 | 872 / 1536 |

Все 32 world-condition пары имеют **точно одинаковое фактическое количество** abstract work adaptive/matched. В номинальном условии сложные 338/892 против matched fixed 272/892; простые 639/644 против single 641/644 (потеря двух). Full фиксированные 2: 1194/1536 при 3072 work; фиксированные 3: 1090 при 4608; нельзя заявлять универсально лучший adaptive compute. 

CAL разрешил 7/8 миров (один отказался). Зарегистрированная политика с fallback single, отдельно matched controls:
| Held regime | CAL-policy exact/work | CAL-matched fixed | CAL-matched random |
|---|---:|---:|---:|
| nominal | 963 / 1705 | 904 / 1705 | 863 / 1705 |
| scrambled | 856 / 1721 | 862 / 1721 | 859 / 1721 |
| attenuated | 884 / 1551 | 871 / 1551 | 870 / 1551 |
| low energy | 926 / 1640 | 887 / 1640 | 872 / 1640 |

Interpretation: экономная адаптация номинально полезна при одинаковом **маленьком** бюджете, в ослабленных признаках почти не вычисляет дополнительно, но при перестановке информативных diagnostic channels полезность ниже single и matched fixed. CAL не распознаёт неизвестную смену зависимости без обратной связи. Несмотря на положительные nominal числа, **held simple-preservation strict gate не выполнен**. Не включать в production; не переносить обученные веса между физическими/synthetic feature schemas. Никакого oracle action ID или coverage как reward. Не утверждаем обучение адаптивной глубины на реальном организме.

## Реальный predecode diagnostic interface (не нативное обучение контроллера)

`physical_observation.py` принимает уже записанный immutable PrefixReceipt из dabe735 — byte-exact physical frame and delivery ledger. Проверяет hashes, clock, source, active zone, delta bytes/nорму и page-labelled resonance membership; разделяет page-labelled / source fallback / zero-dose. Не выводит разрешение GOA, актуальность lease или истинность факта из тега. Наблюдает resonance conflict gap, role spread, реальные zonal/recurrence frames, temporal MESH L2, local grounded mass×afferent L2 (когда канал реально присутствует), отдельно energy/dose. Missing tag/afferent не заменяется нулём. Новый physical envelope schema `blue.predecode.physical.v1` явно **refused for inference** до настоящих paired native outcomes; synthetic utility model отказывает на отличной схеме.

Проверены 26 уже исполненных первых префиксов из восьми реальных owner dabe735, без новых physical ticks. 208 positive delivery rows: 64 с фактическим page label, 144 source fallback (не приравнивать к direct qualified lease delivery). Grounded temporal trace доступен в 6 full-vocab prefixes; в 20 tiny он отсутствует, отсутствие явно сохранено. Все восемь seeds дают 2–4 различные наблюдаемые диагностические подписи по своим запросам. 0 qualified native models, ни дополнительной генерации, ни новой нативной семантической метрики. Это подготавливает read-only доступ к данным для будущего ASAP, который должен быть fitted заново на реальных paired full-native outcomes, не выполнять промежуточный decode.

## Воспроизводимость

Python 3.12.16, NumPy 2.3.5, CPU, без GPU и без новых native physics. 18/18 regression checks passed: capability/energy/no duplicate, exact match, separate chemistry, no quota filler, leakage exclusion, frozen calibration, unsupported schema, raw-prefix provenance and explicit missing evidence.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python foundation.py --worlds 8 > receipt.json
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_foundation.py test_physical_observation.py
# Exact previous Blue dabe735 archive, not a new experiment:
python physical_observation.py ../blue_single_physical_window/receipts > physical_audit.json
```

All synthetic teacher contexts are generated in code. `receipt.json` contains per-world aggregate results, `summary.json` compact summary; `physical_audit.json` contains aggregate observations with exact archive SHA256. No hidden target or trained owner parameters published. Native integration remains opt-in research, conditional on stable content + natural EOS, independent role lease, equal true physical budgets, and simple/retention guard.
