# P2 — точные упакованные ключи и выборочное сохранение receipts

**Итог:** исправлена значительная часть служебной стоимости P1 при сохранении точного вычислительного результата; не универсальная победа на всех cold-наборах. Это опциональная инженерная оптимизация, не новый способ обучения и не изменение геометрии. Frozen V1 и P1 не изменены.

## Реализация

PackedAtlas64 использует размерно-разделенные байтовые ключи без хеш-коллизий ключа: исходные source_id/raw/revision, точные spans, порядок полей, типизированные свойства; int/float и signed zero различаются. Неканоничные входы направляются в исходную V1-проверку. Packed typed сохраняет code/raw/typed, packed full дополнительно сохраняет полные receipts, second_hit сначала хранит точный ключ успешного результата и только при втором попадании допускает receipt. Ghost entries находятся в том же ограниченном LRU; их вытеснение замедляет admission, но не может породить ложный результат. Все свойства owner/thread, сброс при observe/revoke/fit, immutable public output и контроль исходной реализации наследованы P1. Научные поля цели не используются. P2 unit tests 5/5, P1 7/7 ранее.

## CPU квалификация

Три парных мира R1: 5801/local (ранее изученный профиль P1), новые 5861/sparse_mix и 5879/global_mix. В каждом 896 FIT +384 CAL source, 128 held source rows; только split для выбора инвентаря, target не читается. 8 вариантов и отдельные native-like q; новый q меняет фактические байты. Шесть режимов, 3 повторения каждой нагрузки. Проверено 228096 целых GeometryReceipt (38016 контрольных повторов uncached, 190080 сравнений cached/uncached), typed/vector bytes, digest, immutable public vector. Fit summary и snapshot точны; eval не меняет модель. Никаких отклонений. Все режимы CPU one thread; измерение elapsed выполнения encode, подготовка cache prime и validation receipts вне измерения. Общая длительность 314 с, пик 110720 KiB (весь процесс).

Медианный speedup относительно uncached внутри каждого мира, затем медиана из трех. Не усреднялись отдельные вызовы разных миров.

| режим | уникальный cold | 8 вариантов cold | warm 1 prime | warm 2 prime | измененный q warm |
|---|---:|---:|---:|---:|---:|
| uncached |1|1|1|1|1|
| P1 typed |0.91|1.22|5.71|5.20|5.51|
| P1 full |0.85|1.05|22.62|25.75|2.29|
| packed typed |1.19|1.72|4.38|5.59|5.23|
| packed full |1.09|1.40|21.07|20.84|2.80|
| packed second-hit |1.22|1.76|2.96|19.66|4.64|

Абсолютные медианы времени (мкс/encode) по трем мирам, в том же порядке: uncached 1065.0/854.8/854.1/830.6/832.9; packed typed 896.2/491.7/194.8/150.8/158.3; packed full 1057.2/611.4/40.5/41.9/298.8; packed second-hit 874.0/484.9/292.0/42.3/179.3. Медиана абсолютного и медиана парного speedup не обязаны быть взаимно обратными.

**Отрицательное и вариативность:** packed typed unique-cold 0.90–1.42×, packed full 0.72–1.15×, packed second-hit 0.93–1.28×. Следовательно cold overhead уменьшен, но не устранен полностью. Packed full чуть уступает P1 full на повторениях и имеет преимущество по changed-q/cold и памяти. Packed second-hit после одной первичной подачи не знает полного receipt и медленнее; после двух prime 17.68–20.97×. Для меняющегося q packed typed 4.68–5.53×, second-hit 4.62–5.04×. Это не независимые статистические выборки из реального мира и не утверждение о GPU/энергии.

## Реальная память

После последнего workload changed q, среда хранения та же. Десятичные MB, явный de-aliased reachable cache отдельно от консервативного charged bound; RSS не вычисляется из количества параметров.

| режим | reachable cache MB (диапазон) | charged MB (диапазон) | fresh RSS после changed q (MiB) | fresh peak KiB |
|---|---:|---:|---:|---:|
| uncached |0|0|53.31|62992|
| P1 typed |6.843–6.860|12.276–12.325|57.33|71064|
| P1 full |14.964–14.976|~33.55|65.10|90328|
| packed typed |3.991–3.998|6.931–6.958|53.79|67872|
| packed full |9.827–9.838|21.431–21.508|58.91|73856|
| packed second-hit |6.153–6.164|10.509–10.543|58.86|73328|

Fresh-process memory 5801/local same fit/input, direct receipt_sha, changed_sha and model_sha identical baseline in each mode. Peak includes benchmark objects, full ledger, NumPy/runtime, allocation audit temps. RSS после clear не интерпретируется как освобожденная память: allocator и аудит временно держат страницы. Реальная матричная/ledger память не изменена, только cache. Никакого уменьшения числа нейронов/физических тактов или размеров внутреннего знания.

## Рекомендация

Для меняющихся q и повторных исходных наблюдений сначала **optional packed typed**. Для жестко фиксированного источника и устойчивого q возможен packed full; second-hit полезен при смеси новых q и повторяющихся. Не включать автоматически по результатам одного benchmark. Отдельная P3 проверка настоящего native adapter physical-input replay оценивает путь до CA3, без новых native physics. Потребуется реальный A/B end-to-end профиль одинаковых организмов/seed и воспр. receipts прежде, чем говорить об ускорении организма или переносить оптимизацию в multidimensional. При изменении frozen V1/P1 SHA — отказ и новая квалификация.

## Воспроизведение

Из текущей папки, PYTHONPATH на ../blue_hmce_engineering и ../blue_hmce_research; OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1. Запуск python3 -m unittest -v test_packed_cache.py; python3 benchmark_p2.py --out p2_result.json; для трех packed modes python3 memory_probe_p2.py --mode MODE --out memory_p2_MODE.json. Исходная preregistration, raw timing/receipt digests и fresh RSS сохранены. P2_SHA256SUMS требует точного совпадения файлов.
