# BLUE — монотонное расширение геометрии операторов без перезаписи

## Инженерный механизм

`growing_chart.py` развивает предыдущий variable unitary chart: неизвестная новая наблюдаемая операция может объединять уже имеющиеся локальные пространства вместо замены всей координатной системы. Реализован `GrowingChart`, хранящий **тот же immutable root basis и те же объекты старых `LocalUnitary`**. Старые операторы не обучаются и не переупаковываются при добавлении нового. Глобальная routing-топология только объединяется, не разделяет старые блоки и остаётся в 32 complex = 64 real. Численный бюджет учитывает один плотный chart, хранимые операторы и их int64 координаты, плюс глобальное описание топологии. Для нового оператора выполняется FIT-only Procrustes в существующем chart, затем cost-aware graph merge только из имеющихся блоков, под максимумом размера и общего числа коэффициентов. QUAL — один выбранный на FIT кандидат; CAL независимо проверяет cross-leak, support-деревья **между старыми группами** (FIT×CAL cross-power), реальный gain над старой фиксированной разбивкой и CAL-transfer относительно плотного нового оператора. При отказе возвращается тот же исходный объект; не остаётся полузаписанного chart. Источники проверяются по уникальным SHA строк, включая прошлые источники root/append; источник FIT не может использоваться как CAL.

Старая операция `lift(name)` представляется в расширенной группе через строго блочно-диагональные коэффициенты: `as_dense()` совпадает побитово с оригиналом и проверяется при каждой успешной транзакции. Авторитетный исторический путь продолжает использовать исходные объекты в первоначальной детализации — иначе padded floating-point evaluation могло бы сдвинуть результат. Опциональный compiled путь объединяет блоки и математически эквивалентен последовательному up to floating arithmetic; он не заявлен побитово эквивалентным старому execution. Старый basis, сырой/внутренний chart frame, dense-equivalent старых операций и последовательные старые пути остаются неизменными. Никаких внешних меток правильных операторов при выборе, физических тиков или изменений нативного C. Источники закона внешние искусственные, не реальные нативные наблюдения.

## Основной независимый эксперимент

4 новых seed 13791/13799/13807/13829 × 3 уровня шума (0,.10,.25), 128 FIT /96 CAL на операцию, 128 disjoint HELD, одинаковые наблюдения во всех сравнениях. Скрытый начальный chart содержит 16 групп U2, неизвестный плотный basis. E объединяет ранее несмежные пары в 4D/6D/8D complex группы, F дополнительно расширяет 4→8 и6→8; причинный ordered path проверяется на невиденных композициях. Max block8, budget256 новых complex коэффициентов, full bank cap40000 numeric bytes. Ни скрытые пары, ни будущие операции не передаются обучению root. Контроли: fixed prior (структуру старых блоков нельзя менять), dense append (сохраняет старые объекты и учит новый плотный), cumulative dense append (сохраняет собственную историю плотных E/F), full refit из всех действительно наблюдаемых FIT/CAL с тем же cap и отдельно relaxed cap. Fixed prior — сильный prior-typed block контроль в этом математическом домене; истинных semantic HKB-ролей здесь нет.

12/12 root qualified. 22/23 реально попыток E/F qualified (22/24 запланированных; после одного отказа F не запущена). Все 22 квалифицированные расширения восстановили точное мультимножество скрытых размеров. 11 264/11 264 новых HELD cleanup и 5 632/5 632 противоположного порядка. Cleanup лёгкая метрика и не единственное свидетельство. **17 408/17 408 прежних HELD строк побитово** включая исходную state после отказа (16 896 на успешно допущенных шагах), 103/103 dense-equivalent старых операторов и их lifts побитово; 2944/2944 защищённых внутренних chart frames. Basis всегда та же immutable instance. Новая геометрия показала максимальные ошибки inverse 3.17e-15, fused 3.51e-16, fused inverse 3.16e-15, real64 interface mismatch 0.

### Численный результат при шуме .25 (successful matched histories)

| Метод | E (3 qualified seed) | F (3 qualified seed) |
|---|---:|---:|
| Append-only adaptive growth |.07374|.07763|
| Dense append, same previous sparse bank |.11642|.11728|
| Cumulative dense append, own history |.11642|.13067|
| Fixed prior blocks |.73836|.65360|
| Full refit matched cap |.07597|.07700|

Full refit квалифицирован во всех 23 attempted условиях, включая один ошибочно слишком грубый root. При F .25 он чуть точнее нового пути; преимуществу append нельзя приписывать универсальную точность. Но full refit сдвинул собственные прежние prediction E/F в среднем .05805/.04800 (ни одна из 17 408 старых held строк не сохранилась побитово). При .25 собственная истинная prior error refit .06765→.07434, .07516→.07715; у immutable .06765 и .07070 соответственно. При .10 growth E/F .02739/.02999 vs cumulative dense .04479/.05186, refit .02785/.03056. У чистого закона dense/refit и growth практически точны. Cumulative dense append также сохраняет все собственные старые 17 408/17 408 строки: **не уникальное преимущество retention**, разница в low-rank local regularization и памяти, сохранении исходной структуры и старых состояний без повторного FIT.

Негативный исход seed13791 шум .25: начальный bank qualified, но приблизительный chart ошибочно объединил две пары в один U4. Новая операция затем требует разных связей, которые теперь нельзя выразить без выхода из max8 или перестройки прежнего basis. FIT предложил неполную геометрию, CAL error .40936 vs dense .25738, квалификация отказана; старый объект сохранён полностью. Нельзя исправлять такой случай тихой перезаписью root — допускается dense append как fallback либо отдельный явно версионированный requalification.

## Отрицательные вмешательства и независимая причина

44/44 adversarial попытки на 11 завершённых историях вернули **тот же объект** (67 584/67 584 ранее измеренных строк побитово). Dense unrelated —11 FIT-topology refusal; несовместимый CAL закон —11 CAL-transfer refusal; ложный FIT-only bridge между прежде независимыми парами —10 CAL-bridge и1 CAL-merge-gain refusal; недостаточный бюджет —11 budget refusal. Все источники новые; ложный bridge не получил authority от собственного FIT. Unit-тест valid local append демонстрирует допуск новой операции без искусственного расширения, а повторно использованные FIT/CAL строки отвергаются.

Отдельный paired diagnostic, 4 свежих seed13831/13841/13847/13859 при .25. Начальный FIT nested128/256/512 для одного и того же скрытого мира, CAL128 одинаков, последующие пары E/F и HELD также одинаковы. Exact initial pair topology 3/4→4/4→4/4; qualified growth stages 6/8→8/8→8/8; средняя ошибка нового пути по квалифицированным .07194→.05778→.04780. Это независимое свидетельство, что начальная неопределённость chart существенна для необратимого merge. Увеличение источников оправдано **до** фиксации root, а не исправлением старых весов, если последующая обратимость критична. Никакого post-hoc CAL выбора топологии или улучшения held основной панели; main seeds не использованы в диагностике.

## Стоимость

Ширина всегда64 real, старые h не переписываются. Full numeric bank после E/F: 24 320 /27 904 B. Conditional dense append того же sparse предыдущего состояния:38 144/40 704 B; cumulative dense append с двумя своими плотными:38 144/54 528 B. Full refit с общими блоками:29 184/37 888 B. Сохраняются source keys: отдельный логический SHA-256 payload после E/F 35 840/43 008 B (реальное Python storage больше); этот же provenance необходим честным конкурентам. Numeric+compact provenance growth 60 160/70 912 B, cumulative dense 73 984/97 536 B, full refit 65 024/80 896 B. Численный cap40000 определён именно для numeric bank, не для общего архива источников; source archive и Python metadata не считаются «бесплатными» и отдельно раскрыты. Старые raw FIT не нужны append для переобучения, но для научного восстановления данных рецепт/receipt доступен. Full refit должен дополнительно получать старые наблюдения.

CPU latency, .25 qualified paths: sequential growth batch128 median ~273 μs против dense append~210 и fixed prior~263; local fused~110 μs, но холодное fuse~947 μs. Это не преимущество по latency холодного динамического пути на плотном BLAS. Опциональный compiler глобально оплачивает lifted local cache; экономия арифметики/памяти не тождественна экономии wall time. GPU не использован; 0 физических тиков. Native prior response rank limitation остаётся.

## Воспроизведение

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest experiments.knowledge_core_unification.blue_operator_engine.test_growing_chart -q
M=experiments.knowledge_core_unification.blue_operator_engine.benchmark_growing_chart
python -m "$M" --seeds 13791 13799 13807 13829 --output /tmp/growth.json.xz
python -m "$M" --seeds 13831 13841 13847 13859 --root-panel --output /tmp/root-panel.json.xz
```

7/7 unit tests (exact old lift and path, new ordered composition/inverse, compiled path, budget fail-closed, false bridge without CAL, source overlap, local append without merge, invalid budgets and thresholds). `growing_chart_evidence.json.xz` and `growing_chart_evidence_root_panel.json.xz` — complete diagnostic receipts with exact source SHA-256, seeded generator, prior/new graph groups, cross-power bridge witness, budget, controls, preservation and negative results. No main / multidimensional edits.

**Рекомендация**: immutable merge квалифицирован для синтетической структурной operator geometry, снижает интерференцию и цену хранения при достаточном исходном FIT signal. Держать отказ и dense append как честный fallback, не применять автоматическую перепланировку старого chart без отдельной versioned evidence. Не переносить этот результат на нативное обучение без rank/physical qualification. 
