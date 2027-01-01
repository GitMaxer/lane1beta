# Conserved Local Temporal Readout — компонентная локализация

База shared `aa05ed1a466d3bafdaa805b7366ef921a59d864a`, Blue `4249c53230af3f932771e55227c2cc49b40412db`. Реальные классы `GenesisSynapse`, `DendriticTree` (7 ветвей), `USNeuronPool`, `CorticalSynapticMesh`; исходная амплитуда архивных реально доставленных афферентов. Первые четыре такта идентичны; в отделённом тесте развёрнут порядок четырёх последних афферентов. Это counterfactual на компонентах, не повтор ранее прожитой физиологии Flat. FIT/CAL/HELD исходные группы из Blue `blue_single_physical_window`, 6 held source queries, 2 направления, 4 свежих компонентных seed + 2 дополнительных. Повторные уровни тока и прогоны — не независимые организмы.

## Два механизма
1. `conserved_branch`: предыдущие реальные локальные дендритные проводимости → статическое среднее или временной наклон, signed zero-mean unit direction. Перераспределяет не больше 15% L2 текущего дендритного drive, точно сохраняет суммарную возбуждающую проводимость до FP32 округления, общая допустимая доза по худшему направлению, без отрицательного g. Sham меняет пространственное соответствие, но не норму. Нет изменения глобального FF, внешних токенов, обучаемых весов, CA3/HKB или декодера. Пропуск при отсутствии пригодной информации.
2. `conserved_delay`: локальный однократный hold/release внутри существующих восьми тиков. Фиксированный, адаптивный (новизна из предыдущей реально наблюдённой проводимости), перемешанный sham. Клеточная масса за законченное окно сохраняется; последний tick опустошает буфер. На промежуточном такте доза меняется преднамеренно, поэтому нельзя считать первые развилки strict per-tick matched.

## Раздельное компонентное считывание
По 32 нейрона для generic FF и дерева на одном 64-cell пуле, все arms одной топологии. 13 312 + 13 312 + 39 168 компонентных sample-ticks. FIT-only одинаковый tonic 4.0 выбран как первый non-saturated eventful из зарегистрированных значений, 1.5 — штатное значение внешнего тока Column, а не утверждение о полном штатном состоянии. При 1.5: различаются branch/soma 24/24, все arms 0/24 spike/MESH. При 4.0: 70 спайков в held, снова 0/24 различных spike/MESH pairs, одинаковые массивы между arms. Дополнительная общая сетка 2.8–4.4: все interventions совпали со stock по spike/MESH на 216 повторных pair×tone, при наличии нескольких различимых stock pairs. Увеличение фонового тока здесь само по себе не передаёт новый полезный сигнал. Дозы: ошибка суммарной проводимости ≤7.16e-7, hold/release per-cell ≤2.39e-7. Это не энергетические измерения.

## Co-located FF + D1–D7
`coupled_column`: на тех же 64 нейронах FF и дерево сходятся как `g+local` (аналог суммирования в Column.step); все arms одинаковые матрицы и нейроны. В отличие от первой раздельной модели, число параметров на каждый путь больше; не claim равнобюджетного превосходства одной архитектуры над другой. Ни один FF byte при interventions не изменён. Все arms получают те же сырые afferents, общий tonic grid, одинаковую начальную физиологию и prefix. При 1.5 компоненты всё ещё молчат. При 10 предзаданных уровнях тока, включая 1.5, 4 компонентных seed × 6 held source pairs × 10 = 240 повторных условий:

| Arm | MESH distinct pair×tone | Изменённый spike raster vs stock (480 individual sequences) |
|---|---:|---:|
| stock |20|0|
| static|22|65|
| temporal|21|71|
| permuted|23|51|
| fixed delay|24|28|
| adaptive delay|24|28|
| sham delay|24|28|

**Причинная локализация:** `first_event_audit` повторно промеряет все 480 sequences/arm, сравнивает до первого изменённого spike: 71/71 temporal, 65/65 static, 51/51 permuted первых развилок имеют реальные одинаковые суммарные FF/raw/local conductance в каждом такте до развилки с atol1e-5. Temporal max расхождение ≤1.91e-6; перед развилкой stock comparator margin лежит −0.286…+0.324 mV. Изменение реально дошло до spiking comparator, а не только до scores. Эффект локальной структуры возможен в co-located component при близости к порогу. У delay 28/28 first events unmatched по промежуточной дозе (что ожидаемо), поэтому не считать такой result strict сопоставленным. После первой развилки feedback изменяет дальнейшие raw drive: max temporal cumulative raw discrepancy 0.03413 на исходных 4 seed; сохранение local dose условно на фактическом собственном raw, не доказательство одинаковой полной физической траектории. Для всех arms gate и dose accounting не добавляют физических тактов.

**Независимые новые component seed** 15511/15513: 120 repeated pair×tone, MESH distinct stock9, static8, temporal10, permuted6, fixed/adaptive/sham delay8 каждый. Temporal изменяет реальные спайки25/240 vs static31, permuted23. Итого 4+2 seed: MESH stock29/360, temporal31/360, static30/360, permuted29/360; advantage над сильными альтернативами не квалифицирован. Delay identical across all three в event quantities. Фиксированные матрицы, no learning/semantic decode. Не включать автоматически. Следующая точка: настоящий обученный co-located receiver с source/role-specific near-threshold controls и естественной генерацией, а не настройка порога по HELD.

## Учёт и воспроизведение
Завершённые компонентные эксперименты: 13 312 +13 312 +39 168 +39 680 +19 840 +26 880 = **152 192 component-sample ticks** (отдельно 8 регрессий, один из них исполняет дополнительный synthetic component smoke). Последний 26 880 — повторный first-event audit, не новые независимые source owners. Один ранний interrupted audit (ошибка названия переменной в итоговой строке) не учтён. Новых Flat ticks здесь ноль; настоящий native probe ведётся отдельно. CUDA не обнаружена; torch CPU. Числовые JSON сжаты lossless XZ, декомпрессия точно сохраняет SHA256 JSON. `RAW_SHA256SUMS` покрывает распакованные JSON.

Из корня репозитория после checkout жёсткого source pin, без доступа к частным checkpoint:
```
P=experiments/knowledge_core_unification
Q=$P/blue_causal_temporal_integration/component
export PYTHONPATH="$PWD:$PWD/$P/blue_adaptive_synaptic_readout/component:$PWD/$Q"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s "$Q" -p 'test_*.py' -v
for script in conserved_branch conserved_delay threshold_sweep coupled_column first_event_audit; do
 python "$Q/$script.py" "$P/blue_single_physical_window/receipts" --output "/tmp/${script}.json"
done
python "$Q/coupled_column.py" "$P/blue_single_physical_window/receipts" --seeds 15511 15513 --output /tmp/coupled_confirm.json
```
No target/decoder or unpublished checkpoint; the archived raw inputs contain previous own Blue experimental fixtures only. Timing includes observer paths; no full-organism or GPU performance claim.
