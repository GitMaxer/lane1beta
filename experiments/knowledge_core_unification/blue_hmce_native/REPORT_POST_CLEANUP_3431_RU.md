# HMCE: геометрия после извлечения CA3 — нативный причинный тест seed3431

**Итог:** источник конфликта не только исходное смешивание признаков. Реальный
CA3 способен отбросить уже разделённую геометрию, возвратив один сохранённый
cue для двух противоположных отношений. Source-dependent остаток после
штатного выбора CA3 сохраняет различие до Cortex/Mesh/SLL. Это подтверждено
не только изменением q, но реальными afferent/spike/read и 50 257 score
bytes. Согласованная source-independent ротация не устраняет конфликт.
Специфического преимущества исходного typed направления над source-dependent
sham не установлено. Малый механический тест не доказывает приобретение
ответов или перенос знания.

## Условия

Свежий seed3431, точный runtime 87de8c34… и V1 ca2a99…; Flat4×256 native
coincidence SLL, GPT-2 BPE50 257, Torch2.14.1+cpu/numpy2.3.5. Шесть arms от
одного pristine owner/W/RNG/clock, 6/6 точных восстановлений. Exact stock
wrapper-off/on parity2/2 включая полные физические/нейрофизиологические
receipts. Четыре урока на arm/40 настоящих тактов; paired source schedule
(сознательно две противоположные перестановки одной пары участников,
один шаблон и вопрос, разные targets). Held ещё две противоположные
перестановки новой пары участников, третий шаблон. Оба участника и все
геометрические признаки получены из наблюдаемого raw input; parser — явно
заданная ограниченная грамматика, не приобретённая роль. Нет внешнего
правильного ответа, row override или изменения logits в адаптере.

На arm stock, adaptive, sham — обычный native cleanup либо .35 rad
source-only cue до cleanup. Post_adaptive, post_sham, post_uniform —
нет модификации каждого реального stock CA3 cleanup, address, row selection
или telemetry; только выбранный cue после stock возврата, до actual prep.
Тот же новый 64D cue проходит реальную физическую preparation и native
read/writer. Post_sham — ортогональная source-dependent ротация, сохраняет
часть информации и тестирует специфичность ориентации. Post_uniform —
одинаковое для всех источников направление fixed seed343103, тот же угол/
норма, независимое от source, более сильный контроль наличия source info.

| Arm | Actual CA3 new / merge | Row conflicts | Exact score collision pairs/4 | Все первые eventful/8 | Full exact/8 | W dose | Train spike count proxy |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock |2/2|2|4|8|0|2.506448|5785|
| pre adaptive |4/0|0|2|8|0|2.506258|5799|
| pre sham |4/0|0|1|8|0|2.506614|5784|
| post adaptive |4/0|0|0|8|0|2.506258|5799|
| post sham |4/0|0|0|8|0|2.506614|5784|
| post uniform |2/2|2|4|8|0|2.513606|5815|

Для всех трёх post arms, во всех4 противоположных парах после обучения:
**stock выбранная строка и фактически возвращённый base pole byte-identical**.
Post adaptive и post sham независимо различают4/4 delivered cue и complete
score bytes; uniform0/4, одинаковый base→одинаковый cue→тот же score.
До CA3 adaptive раскрывает реальные train row collisions, но обе held пары
теряют отличие на следующем извлечении; pre sham одна held пара тоже
теряет его. Для post adaptive/sham actual writer rows4 unique. Uniform
имеет2 ambiguous row, как stock. Это не просто изменение угла: условия
согласованы по actual norm/angle, uniform не передаёт информацию источника.

Физическая причинная цепочка: во всех4 обратных парах stock/uniform
совпадают actual zone afferent bytes и spikes во всех четырёх первых
decoder ticks. Pre adaptive различает afferents4/4 только у двух train пар,
spikes2/4 и3/4; обе held пары одинаковы. Post adaptive отличает actual
afferent4/4 у всех4 пар, spikes различны соответственно2,4,3,4 ticks.
Post sham отличается afferent4/4 у всех4, spikes4,3,0,4 ticks; в одной held
паре при отличии afferent реальная спайковая картина остаётся одинаковой,
но downstream read/score различаются. Это ещё не доказательство корректной
семантики, read availability или улучшения обучения.

В каждом arm 8/8 immediate EOS, 0 exact и 0 correct-prefix EOS; content
rank1 без EOS stock3, pre adaptive3, pre sham2, post adaptive3, post sham3,
post uniform3. Не выбирать post в качестве квалифицированного кандидата
приобретения знаний. Следующий независимый bidirectional continual
приоритет dense_matched + dense-specific sham vs stock на seed3481
(предварительно лучший aggregate14/24 в 3389, но не квалифицирован).

## Полная физическая проверка

24 реальных урока, 240 физических train ticks = 48 PREP +96 ONSET +96 STOP,
48/48 actual scored updates, 24 actual CA3 write joins. 118 свободных
наблюдений,604 actual physical free ticks,170 full 50 257 score receipts,
140 source/geometry joins. Все240 train frames независимо связаны с
нативными teacher position tick IDs и подготовительным cap observer
байт-в-байт; все604 free frames exact joined. Actual Mesh chemistry frame,
actual 4×1×64 zone afferents, actual pyramidal step unchanged AMPA/NMDA/GABA
conductance и applied scalar controls, NeuronOut `v_s_pre_reset`, `theta_eff`,
spikes bytes vs actual zone frame, actual stored post-state Ca/ATP/ADO/
refractory/afferent/inhibitory currents. Это пассивный наблюдатель без
модификации физики. Никакой причинной модуляторной настройки не выводится
из статистических корреляций. Spike count — proxy, не measured energy.

Точная source transport reconstruction: original source bytes и atlas
snapshot воспроизведены; все transformed cleanup/pre и post cue bytes
совпали с реально переданными, uniform same-base invariant проверен.
Actual stock-bare/wrapped full physiology frames bytes 2/2 exact.
Полные outputs и source/control receipts без отбора успешных случаев.

## Reproducibility

`POST_CLEANUP_PREREGISTRATION.md`, `results/post_cleanup_3431.launch.sha256`,
`SHA256SUMS_POST_3431`, exact runtime+geometry seeds/source pins, raw JSONL
620 строк/138531586 bytes, SHA256
`b8f6bdaf39ca913801da8489190ce06049b0cab7c7ed3efbc63a11d2c5f1e57d`, lossless
three gzip parts with index. Streaming v3 independent re-audit packed index
byte-identical to original summary. Physiology and paired source-specific
transport audits separate. CPU wall968.6s, peak RSS985180KiB. No GPU,
production activation, or main change.
