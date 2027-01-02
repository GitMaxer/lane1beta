# Conserved branch competition and provenance-aware MESH integration

База Blue `3ea539363a54059f779e6cc888747f90f5338864`, physical source `aa05ed1a466d3bafdaa805b7366ef921a59d864a` (NKB3 `3cc645e` добавляет интерфейс, не меняет эти старые классы). Новая проверка компонентов и неизменённых исторических native receipts; не новый Flat run. Никаких внешних targets/decoder/weights или повторной HKB.

## 1. Дендритная конкуренция под локальным состоянием

Используются реальные классы GenesisSynapse, семиветьевой DendriticTree, USNeuronPool, CorticalSynapticMesh, 64 co-located клетки, исходные измеренные FF афференты из предыдущего Blue archive. Первая волна 4 тика идентична. После неё history содержит фактически наблюдавшиеся branch activities D1–D7, умноженные на собственные alpha дерева. Выход g_tree меняется через zero-sum unit direction на допустимых клетках: только energy≥0.6 и refr≤0; предыдущий наблюдавшийся comparator margin регулирует вес `1/(1+abs(margin)/1mV)`; **порог не изменяется**. Общий feasibility cap — 15% от текущей нормы проводимости × средняя энергия, ограничен неотрицательностью всех сравнимых arms. Один условный бюджет для всех направлений на одном состоянии. Внешняя тоновая сетка заранее фиксирована (1.5, 2.8…4.4) и одинакова во всех arms; это контролируемый component challenge, не изменение Native Flat.

| Arm | MESH distinct held pair×tone (4 component seed; 240) | На 2 дополнительных seed (120) | First changed spike vs stock (720 individual sequences суммарно) |
|---|---:|---:|---:|
| stock |15|8|0|
| static |20|9|51|
| slope |11|12|43|
| sensitivity only |13|11|74|
| gated slope |14|13|53|
| gated permuted sham |14|11|53|
| gated static |16|9|60|

Для всех изменённых first events фактическая суммарная raw/applied/global conductance совпала до развилки в каждом такте с abs tol 1e-5. Внутри интервенции локальное суммарное сохранение ≤9.37e-6 (FP32); все перераспределения только по допустимым клеткам, norm cap общий условно на собственном состоянии. После развилки feedback может менять raw; не claim равенства полного физического пути. При tonic reference 1.5 никто не получает событийного преимущества. На 4+2 новых component seeds (15601,15607,15611,15613 плюс 15617,15619) суммарно 59 520 component-sample ticks, включая FIT/CAL stock и repeated held grid. Native seeds в другом исследовании могут иметь совпадающие числа; component owners не являются Flat owners и не считаются дополнительными независимыми организмами. 6 исходных held source pair, те же архивные источники, не 360 независимых источников.

**NO-GO для политики автоматической физиологической конкуренции:** gated slope изменяет comparators, но 27/360 MESH distinct против 29/360 static, 25/360 sham. Результат меняется между seed. Sensitivity-only 74 first events, но только24 pair contrasts; число изменённых спайков не равно сохранению информации. Не оптимизировать на приращение событий или максимальный margin. Без trained receiver не обучать полезность на surrogate.

## 2. Проверка temporal MESH, учитывающего provenance

`mesh_event_integration.py`: в каждой реально сохранённой MESH frame проверены SHA, dtype, shape и физический clock. Нативные final_source=-2 (recurrent) и -1 (silence) не являются прямыми зональными победителями. Прямой зональный победитель сам по себе не даёт роль HKB, не создаёт новый lease. 8 сравнительно простых equal-population-width diagnostic features: stock final, mean, EMA, signed time moment, direct-only moment, zonal signed direct moment, matched spatially permuted sham, first-difference path. Никакого изменения реального MESH/SLL. Все outputs одинаковой ширины 32/128 в зависимости от архивного owner; временные accumulators измеряются отдельно от decoder dimensions.

52 реальные архивные comparator pairs (12 full-vocab). Материальное отличие MESH (>1e-6 max abs) есть только 7/52, строго те же 7 имеют отличия local spikes и final_source tags, все 8 features различают ровно эти 7. **0/12 full-vocab** actual pair contrasts для всех способов, 0 local spikes/tags. Нет скрытой информации, которую новое объединение способно восстановить из неразличимых событий. Различия тонких FP32 округлений не считаются победой.

Отдельный detached numeric control на тех же кадрах: reverse только ticks 5–7, сохраняя final, исходный prefix и exact multiset. Stock final/mean 0/52, EMA и moment 52/52, direct/zonal/sham 46/52, naive path 0/52 (линейный telescoping провал). Замена только direct zone tags при неизменной activity: zonal и sham 52/52, остальные 0; это проверяет способность представлять provenance, но не HKB смысл и не преимущество перед sham. Кадры переставлены как offline контроль, физика не переисполнялась. Реальных новых native ticks здесь 0.

Вывод: временная интеграция остаётся полезной после появления отличимых физических событий; передача семантического различия должна сначала достигнуть компаратора. Не создавать дополнительные decoder features на одном лишь численном контрасте. Повторный аудит исходного native memory и точных tagged events безопаснее подмена отсутствующего сигнала.

## Воспроизведение

```
P=experiments/knowledge_core_unification
Q=$P/blue_conserved_synaptic_readout/component
export PYTHONPATH="$PWD:$PWD/$P/blue_adaptive_synaptic_readout/component:$PWD/$Q"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s "$Q" -p 'test_*.py' -v
python "$Q/branch_competition.py" "$P/blue_single_physical_window/receipts" --output /tmp/branch_competition.json
python "$Q/branch_competition.py" "$P/blue_single_physical_window/receipts" --seeds 15617 15619 --output /tmp/branch_competition_confirm.json
python "$Q/mesh_event_integration.py" "$P/blue_single_physical_window/receipts" --output /tmp/mesh_event_integration.json
```
8 focused regressions, CPU one-thread; CUDA unavailable. Журналы XZ сжаты lossless; `RAW_SHA256SUMS` для исходных JSON. Нет утверждения нативной полезности или hardware energy/tick speedup.
