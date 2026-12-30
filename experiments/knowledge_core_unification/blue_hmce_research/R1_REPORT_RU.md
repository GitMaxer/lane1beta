# R1 — независимое сравнение геометрии HMCE×UKC: 9/9 миров

**Область доказательства:** DETACHED синтетика, не native owner/CA3/Cortex/Mesh/SLL, не генерация и не физические такты. Исходный Engineering `typed_geometry.py` SHA-256 `ca2a99f66847c1429af6506b7c6c28c50e24b8e0f727b00e4cf5134997548e3c`; HMCE `ba94d96c…`, UKC `e6b2d20…`, Blue `c927dd1…`. Новый источник и withheld комбинация отличаются от прежних HMCE-B1/H2/H6. Все 3 заранее заданных seed 5323/5347/5351 × 3 семьи local/sparse_mix/global_mix завершены без выбора благоприятного мира или подгонки по held.

## Набор и методы

2,368 независимых сырьевых источников/мир, суммарно **21,312**, 896 FIT (768 ordinary +128 path), 384 CAL, 1,088 held. Раздельные seed, literal identity, A numeric measurements, B positive/explicit absence/unknown, role/context/path source witnesses. 768 FIT и 384 CAL ordinary на известных сочетаниях; 256 withheld novel role-context combination, 384 новых источника на известных сочетаниях, 128 не enrolled identities, 128 ordered path, 192 strict role/context/wrapper isolate источников. Роли, категории и источники здесь наблюдаемые синтетические свидетельства, **не автономно распознанная семантика**. Модель не видит скрытых классов-ответов; независимая 64D ridge-проверка обучается только на FIT labels, geometry не подстраивается по held. В строгих парах весь физический base64, численные A/B, identity и остальные факторы совпадают byte-exact, меняется только literal role или context, порядок path либо wrapper. У path обратная последовательность имеет тот же bag и тот же base. Это доказывает отделимость направленного наблюдаемого свидетельства, а не знание ролевого типа внутри организма.

8 вариантов: stock физический64, A-only/B-only, фиксированный typed, адаптивный sparse, плотный с ограничением бюджета, полный dense, matched-angle/norm sham. Сравнение `physical64` actual transported input и `typed64` internal chart ведётся отдельно. Нормы физического входа совпадают; детерминированный sham — глобальный permutation/sign residual при том же угле, без доступа к target. Адаптивный bridge budget 756–1,016 коэффициентов, dense_matched640–896, dense2,424, fixed0 (без обучаемых мостов). **Не заявляем точное равенство active bridge budget**: factorized dense ограничен сверху sparse budget, а ridge readout capacity одинаковый. Это не физический energy-matched тест.

## Результаты: delivered physical64

Общие абсолютные числа по одинаковым 9 миро-панелям. Units: новые сочетания /2304, новые источники знакомых сочетаний /3456, строгие role/context пары /288, ordered path пары /576, identity top1 new known source /3456, unknown accepted gallery /1152. Pair означает обе правильные противоположные synthetic targets.

|Вариант|Новые сочетания|Новые источники|Role pair|Ctx pair|Ordered path pair|Identity top1|Unknown accept (ниже лучше)|
|---|---:|---:|---:|---:|---:|---:|---:|
|Stock|1832|2873|0|0|0|3189|66|
|A-only|1828|2875|0|0|0|3192|87|
|B-only|1825|2864|0|0|0|3142|81|
|Fixed|1829|2885|29|29|95|3196|95|
|Adaptive|1835|2892|26|20|94|3194|89|
|Dense matched upper bound|1830|2895|41|22|99|3210|92|
|Dense full|1838|2893|30|22|101|3202|80|
|Sham|1823|2873|12|12|84|3190|91|

**Не путать геометрическое различие с правильностью.** Все fixed/adaptive/dense/sham устранили 288/288 exact role collisions, 288/288 context collisions, 576/576 path-order collisions, но paired accuracy остаётся низкой. Все 288/288 wrapper-only pair в каждом варианте byte-exact (это идеализированное настоящее held source literal/geometry invariant). Все варианты со статическим path omitted: 0/576 exact opposite pair; ordered fixed/adaptive/dense/sham выигрывают, но sham также использует внешне наблюдаемое изменение. Adaptive vs sham held novel: +0.52 процентного пункта mean, 5 миров лучше/1 равно/3 хуже; adaptive vs stock +0.13 pp. По семьям adaptive local86.07%, sparse77.08%, global75.78%; stock85.55%,76.82%,76.17%. **Адаптивные мосты не показали универсального причинного преимущества.** Dense_matched значительно лучше на supplied role-only pair, несмотря на меньший реальный bridge budget; fixed лучше adaptive на role/context/path paired. Random-negative held novel 587–598/2304, около случайной четверти; нет утечки заданного случайного ответа в кандидат.

Внутренняя `typed64` identity из literal anchor механически стабильна; adaptive vs sham все статические ridge метрики точно совпали 9/9 миров (перестановка residual координат ортогональна и readout эквивалентна). Typed A-only A measured RMSE .0256, fixed .0308, adaptive .0331. В physical64 A RMSE stock .0631, adaptive .0670, B true F1 stock .9704, adaptive .9702. Выбор архитектуры не доказан по одной метрике. Unknown authority status в Atlas точен; gallery unknown acceptance — отдельный эмпирический диагностический порог из CAL known impostors (stock66, adaptive89, не считать истинность из proximity). Это наблюдаемая literal authority, не inferred identity recognition.

## Контракты и ресурсы

- 9/9 worlds, 21,312 unique source rows ×8 arms =170,496 exact geometry receipts; source span/determinism/split/path tests 6/6 PASS. 170,496 literal identity-status и A/B property-state receipts без ошибок, supplied typed anchor bytes неизменны между всеми source views и вариантами. Все held eval модели snapshot unchanged. Actual per-row adaptive/sham max angle delta1.93584e-8 rad, norm delta3.19236e-8. 64D query finite and same norm, stock byte-exact actual base.
- Сумма однопоточного CPU времени самих 9 runs 213.67s, максимальный RSS198,852 KiB. Это timing данной NumPy реализации, не физический throughput или energy. Все геометрические/синтетические шаги записаны без native update claims.
- Полные `source_rows.jsonl.gz`, `geometry_receipts.jsonl.gz`, `vectors_weights_predictions.npz`, exact `bridge_snapshot.json`, `report.json` и world index содержат source bytes/spans, gold отдельно, 64D arrays, actual readout matrices/predictions, norm/angle, hashes, active bridges, source receipts. `R1_AGGREGATE.json` содержит world-level contrasts, не псевдо-iid confidence. Никаких held-adjustments.

Воспроизведение: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 test_dataset.py`; затем из этой директории `python3 benchmark.py --out NEW_DIR --seeds 5323 5347 5351 --families local sparse_mix global_mix` (совпадающий pinned sibling Engineering module; время и ZIP metadata могут различаться, raw source/vector hashes проверять). Фактический цикл был разделён на `r1_primary_part1/2/3` для раннего отчёта, но весь протокол, код и candidate SHA одинаковы. `python3 summarize.py --r1 r1_primary_part1 r1_primary_part2 r1_primary_part3 --out NEW_SUMMARY.json`.

**Дальше** R2 только на этих frozen геометриях проверяет A→B/B→A, exact retained same prior-correct rows, actual dose-matched local detached readout, поскольку статический ridge не способен выявить преимущество блочной организации перед перестановочным sham. Нативный эксперимент обязателен для causal organism claims.
