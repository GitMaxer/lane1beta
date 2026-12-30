# R4 — связывание двух идентичностей и направленной траектории

**Статус:** отделённый синтетический CPU; 9/9 независимых seed×законов измерения (5527/5531/5557), 42 504 уникальных источника, 340 032 квитанции восьми вариантов (каждая содержит два 64D пространства); 152.40 с, пик 117 292 KiB RSS. Не нативные CA3/Cortex/Mesh/SLL, не обучение генерации или EOS. Роли и порядок явно свидетельствуются исходными байтами, а не угадываются организмом. Известность — точный authority FIT, не задача классификатора. Никакого изменения main или R1–R3.

## Результат

Независимый FIT-only ridge общего считывания, одинаковый 64D+intercept и число параметров во всех вариантах. Новый unordered dyad *и* новый unordered path одновременно: 4 176 строк; 2 088 пар противоположных ролей/порядков/перефразировок. Число полностью верных противоположных ролевых пар (оба actor и receiver) / траекторных пар (оба endpoint и direction) / перефразировок (обе роли+траектория):

| physical64: реальный синтетический сенсор + .35 рад | Role | Path | Para joint |
|---|---:|---:|---:|
| Stock | 1335 | 683 | 754 |
| Статический bag | 1338 | 684 | 784 |
| Fixed directed | 1728 | 709 | 787 |
| Signed VSA | 1588 | 726 | 804 |
| Learned global | **1796** | **1049** | **1134** |
| Learned local | 1753 | 755 | 857 |
| Matched sham | 1643 | 456 | 572 |
| Aligned permutation | 1729 | 677 | 753 |

В pure typed64 signed VSA без обучаемых мостов достиг 2088/2088 по всем 3 парным критериям. Static bag 0/0/0; fixed directed 2088/0/12. Global 2088/1392/1396, local 2072/740/872, matched sham 1016/0/5. В fixed направленность роли сохраняется, но простая e0+.55e1 смешивает две проекции и конкретный readout не декодирует второй endpoint на новых сочетаниях. Signed position VSA разводит их. Это **считывание поданных ролей и порядка**, не самостоятельное приобретение знания.

### Ключевой причинный отрицательный результат: локальная калибровка ≠ общий язык координат

На стабильном сенсоре общие измеренные карты набраны 3/3 миров (912 коэффициентов), локальные не нужны. При контекстно меняющихся сенсорах 3/3 миров успешно квалифицируют как shared, так и шесть локальных карт (3648 коэффициентов); физические траекторные пары: stock 48/696 → global 361/696, local 67/696, sham 11/696. Pure typed global и signed VSA 696/696, local **44/696**. Ролевые пары physical stock 619, global686, local643. На стабильных сенсорах global 688/696 траектория против stock635, fixed659, signed VSA638, sham445. Следовательно локальные координаты реконструируют физическое измерение, но при разных локальных поворотах один общий считыватель вынужден смешивать несогласованные пространства. Глобальное выравнивание — отдельная следующая гипотеза, не доказанное решение.

Random-view отрицательный закон: все 3 мира отвергли все карты; local/global возвращают fixed. Physical path typed evidence transport .35 рад почти бесполезен (global/local0, signed VSA2/696). Pure signed VSA всё равно 696/696 — контраст показывает предел утверждения о геометрии, а не способность нативного контура. Обучаемые карты имеют разные фактические параметры; нет заявления о равном active bridge budget, только одинаковый readout и matched sham фактического local.

Скрытая независимая additive relation: physical stock 2560/4176, global2658, local2593, signed VSA2557, sham2457. Сложный modular relation: stock1014, global1001, local989, signed VSA1058, sham1029; около 25%, нет убедительного усвоения нелинейных связей. Random label: stock1093, global1071, local1078, signed VSA1102, sham1034; около случайного уровня. Geometry не решает латентное композиционное знание автоматически.

### Проверки и ограничения

- 9/9 fit/cal/held групповая изоляция; literal source spans, оба направления участников и пути, стабильная identity authority; held только read. wrapper'ы детерминированы и синтетические — это инвариантность оболочки при одинаковых наблюдаемых ролях/событиях, не natural-language semantic parse.
- Pure typed: 2088/2088 точных held-joint пар оболочек у всех non-stock, ни одной у шумного physical. Сравнение typed/permuted: 42504/42504 точно одинаковые предсказания по каждой из 10 задач, vector conjugacy 0. Перестановка в physical transport не обязана быть эквивалентной: меняется ориентация к stock.
- Local/sham: max norm gap 2.77e-8, max dot gap к fixed 3.52e-8, 42504 точных anchor, common physical angle error ≤1.64e-8 рад. Sham случайно искажает направления, не несёт одинаковую информационную структуру; это контроль величины возмущения, не доказательство информационной причинности.
- 6/6 unit tests; модель заморожена. Полные исходные UTF8, span, измеренные base64, обе chart64, все FP64 W, предсказания, map bytes, квалификация и хэши в raw архивах. Нативный эксперимент должен отдельно измерить физическую передачу через CA3/Mesh/Cortex/SLL и свободную генерацию. Не продвигать как готовое ядро.

## Воспроизведение

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m unittest -v test_dyad_binding
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 dyad_benchmark.py --out r4_reproduction
python3 summarize_r4.py $(find r4_reproduction -name report.json | sort) --out r4_reproduction_aggregate.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 verify_r4.py $(find r4_reproduction -name report.json | sort | xargs -n1 dirname)
sha256sum -c R4_RAW_MANIFEST.sha256
```

Actual per-world metrics in R4_AGGREGATE.json; prereg R4_PREREGISTRATION.md. Raw archives r4_primary_part1/2/3 are never changed by reproduction.
