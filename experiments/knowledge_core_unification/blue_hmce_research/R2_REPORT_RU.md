# R2 — равная фактическая доза не подтверждает преимущество глобального адаптивного readout

**DETACHED, не native SLL:** независимая NumPy локальная cross-entropy rank-one пластичность по замороженным геометриям R1. Никаких физических Cortex/Mesh/CA3, тактов, языка, GPU или имитации нативного writer. Это последовательная проверка тех же 9 уже исследованных миров R1, не повторная независимая новая выборка. Пререг `R2_PREREGISTRATION.md` до запуска. Целевая задача одна и та же скрытая 4-классовая relation; A = обычные источники ролей 0/1, B = 2/3 (не typed A/B свойства). Идентичность и часть факторов общие. Источник/роль извне наблюдаются, не выводятся. Отдельно random-label negative control, без защиты margin. Оба порядка A→B/B→A, два пространства `physical64` и внутреннее `typed64`, все 8 вариантов R1. Варианты не выбирались по held.

## Реализованный бюджет

Один shared readout 64×4=256 коэффициентов во всех arms, одна исходная W, нормированные признаки, одинаковая фиксированная source schedule. Ровно 384 FIT источника каждой фазы ×2 эпохи =768 уроков, 1,536 на arm. Общая фактическая доза каждого шага = min(.035, min raw gain-.1 update norm всех arms), без искусственного amplification. **72/72 world×space×task×order runs, 110,592 teacher positions, 884,736 реальных detached FP64 записей W**, 0 zero budget, 8,187 under-cap teacher positions. Cumulative common dose per run47.4816–53.7600; на всех arm-обновлениях max actual mismatch1.4919e-16, max over raw1.4919e-16 (округление), не approximate requested-only. Модели bridge frozen; readout budget match точный, bridge counts разные как R1. Три unit tests PASS: реальная softmax outer-gradient, фактическое изменение веса equal dose, retained same case vs equal aggregate count. 9 world CPU sum18.13s, peak RSS98,104 KiB; это не энергоэффективность, не нативный throughput.

## Новые held role-context сочетания, actual delivered physical64

В каждом порядке 1,152 старых и 1,152 новых held probes по 9 мирам. «Старые сначала» = exact после фазы первой; «Те же сохранены» требует тот же конкретный source case correct после новой фазы, а не равного aggregate. Δ новых относительно после фазы первой.

|Порядок|Вариант|Старые сначала|Те же сохранены|Старые после|Новые после|Δ новых|
|---|---|---:|---:|---:|---:|---:|
|A→B|Stock|747|682|769|788|+100|
|A→B|A-only|712|642|761|770|+135|
|A→B|B-only|716|636|754|751|+102|
|A→B|Fixed|718|649|755|770|+102|
|A→B|Adaptive|706|631|743|763|+106|
|A→B|Dense matched|718|648|756|768|+106|
|A→B|Dense|709|635|747|768|+107|
|A→B|Sham|708|645|754|766|+112|
|B→A|Stock|721|643|773|793|+95|
|B→A|A-only|707|602|740|784|+134|
|B→A|B-only|699|620|746|787|+115|
|B→A|Fixed|711|621|752|798|+116|
|B→A|Adaptive|707|611|742|788|+122|
|B→A|Dense matched|710|620|750|798|+123|
|B→A|Dense|708|614|745|794|+123|
|B→A|Sham|691|605|733|778|+95|

**Причинного преимущества adaptive по continual readout нет:** A→B хуже stock/fixed/dense_matched/sham на exact retained и new final. B→A небольшое +6 same-old и +10 new vs sham, но stock/fixed/dense_matched лучше и число конкретных потерянных old у adaptive больше sham86→96. A→B adaptive vs sham old same-retained лучше 3 мира/1 равен/5 хуже; B→A 5 лучше/2 равно/2 хуже. Нельзя выбрать только удобное направление или считать aggregate rise сохранением: stock A→B old count 747→769, однако те же сохранены682 и потеря65. Internal typed64 не спасает: A→B adaptive old482/578 retained,new606 vs sham483/579,new606; B→A466/561,new632 vs sham470/564,new634. Эти почти одинаковые результаты ожидаемы для глобального permutation-sham под неструктурированным readout; same orientation random init даёт мелкие отличия, не null-exact equivariance. Gradient conflict cosine — самостоятельная диагностика, не основание объявлять механизм: снижение числа negative gradients на internal typed adaptive не превратилось в лучшую retention. Random-response new final на held около 270–303/1152 на всех группах и обоих направлениях, т.е. случайная четверть; не доказано самостоятельное смысловое знание.

**Инженерный вывод:** одного typed vector + небольшого адаптивного bridge rotation при глобальном readout недостаточно. Локальность карты должна быть доступна **оператору пластичности**, иначе permutation-semantics представления не имеет причинного преимущества. Нативное подтверждение требует выбирать source-qualified локальные изменения, отдельную абляцию soft-margin, и сравнивать actual held responses/learned EOS, не только движение геометрии. Следующий исследовательский кандидат: source-supported локальные A/B updates при сопоставимом бюджете, смешанные novel A+B факты и permuted-locality sham с одинаково активными координатами; без утверждения autonomous role discovery.

## Воспроизведение

`python3 test_continual.py` (3/3); `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 continual.py --r1 r1_primary_part1 r1_primary_part2 r1_primary_part3 --out NEW_R2`; затем `python3 summarize_r2.py --r2 NEW_R2 --out NEW_AGGREGATE.json`. Фактический цикл `r2_primary_part1` + `r2_primary_part23`, `R2_AGGREGATE.json`. В каждом `.npz`: exact FIT source index and labels, shared per-step norm, individual raw/actual norms, W SHA for every actual writer, endpoint W and predictions; hashes в JSON. Source receipt-index link проверен к R1 archive. Никаких native updates включённых в атомарный счёт.
