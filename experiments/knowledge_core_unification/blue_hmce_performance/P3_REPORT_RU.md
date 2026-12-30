# P3 — точный replay нативной CA3 границы (без новых физических тактов)

**Итог:** опциональный кеш P1/P2 проверен через текущий настоящий entry point native_adapter.direction + transport на фактических ранее записанных CA3 raw q. Все целые direction receipts, scalar norm/angle и итоговые FP32 bytes воспроизведены точь-в-точь относительно реального механического опыта 3371, без нового изменения нативного исходника. Это доказательство совместимости до границы, не новое обучение организма и не полный native benchmark.

## Материал и gate

Pinned artifacts: native_adapter.py SHA 7394c2fa…, source_panel.py e94640c8…, mechanical_3371.part-000.jsonl.gz cb127388…. Из последнего берутся только реальные fit/source/geometry/query/transport receipts, без targets, teacher или logits. Реконструкция исходного A-only fit/cal и 64D atlas: 12/4 исходных групп, 24/8 участника, model SHA d979a599cd4aaa7fb85839cb88c6eeb4b8cbe9487d15bdaded78b4e67786ed33. Native mechanical source directions: 4 знакомых source groups, 8 source×mode directions, 16 фактических cleanup queries adaptive/sham, dtype little-endian FP32. Stock passthrough не использует atlas и не входит в replay.

Первая попытка остановилась ДО output проверки: сохраненная JSON summary заменяет внутренние Python tuple списками (только bridge sources; SHA модели совпадал). Сохранен initial failure; единственная корректировка — сравнение сохраненной summary после точного JSON roundtrip, тогда как cached и live baseline сравниваются как исходные Python objects. Никаких допусков для векторов/углов/receipts не введено. Две успешные серии следом, вторая повторена с очищенными от абсолютных путей cProfile filenames. В последней серии 4320 целых replay checks по режимам + проверка 16 исходных recorded receipts и точный fit/snapshot. Совпало всё; пик RSS 44624 KiB.

## Измерение actual adapter entry point

В таблице cold — старт пустого cache, 16 последовательных реальных q (внутри уже повторяются источники, так что НЕ уникальный cold). Warm — 40 проходов того же panel. CPU 1 thread, elapsed direction/transport без проверки результата внутри таймера. Медиана из 5 cold passes, 40 warm passes. Собственная стоимость native adapter parse, observation validation, binder, receipt construction, transport включена; downstream physical cleanup не выполнялся.

| режим | cold мкс/query | warm мкс/query | cold speedup | warm speedup |
|---|---:|---:|---:|---:|
| baseline |1574.1|1490.2|1.00|1.00|
| P1 typed |845.7|477.1|1.86|3.12|
| P1 full |899.5|368.4|1.75|4.05|
| packed typed |876.2|479.8|1.80|3.11|
| packed full |758.3|361.0|2.08|4.13|
| packed second-hit |831.3|445.7|1.89|3.34|

Первый успешный replay дал full packed warm 3.95×, typed packed 2.08× вместо 3.11×, подтверждая вариативность elapsed на общей CPU среде. Не выдавать одну короткую серию за универсальную оценку latency. Профиль 320 baseline replay calls: direction 0.907с cumulative, V1 encode 0.707с/640 вызовов, typed 0.602с, raw 0.330с, code 0.202с/8960 вызовов, validate 0.177с/2560, receipt_sha 0.133с; inclusive overlap. Смысл: повторный source encode — существенная часть именно этого entry point, но parse/receipt/binder/transport ограничивают полный speedup даже при идеальном source cache.

## Ограничения

Фактические физические q из прежнего опыта, но новые physical ticks = 0, новое обучение = 0, GPU/энергия/whole-organism latency не оценивались. Малая панель знакомых повторяющихся источников; high warm speedup не предполагается для любой новой сцены. Нативный adapter вычисляет typed direction с base_query=None, так что реальный меняющийся q идет в НЕ кешируемый transport после source-only direction. Это объясняет преимущество packed full в этом узком replay, в отличие от generic P2 изменяемого base_query. Для нового integration выбрать cache policy по фактическому callsite и проводить одинаковые A/B native receipts. Не менять core/main.

Воспроизведение из текущей папки: PYTHONPATH на ../blue_hmce_engineering, ../blue_hmce_research, ../blue_hmce_native; OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; python3 replay_native_boundary.py --out p3_result.json. P3_SHA256SUMS проверяет исходники и отчет; replay сам fail-closed проверяет upstream artifact pins.
