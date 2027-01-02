# BLUE — Early physiological working point & phase-safe admission

**Итог: NO-GO для включения коррекции в ядро.** Обнаружен сильный эффект рабочей точки на физические спайки, но независимый прирост семантического чтения не доказан. Важный небольшой сигнал в зеркальном тесте требует точного дозового мостика и квалифицированного receiver. Не меняем production, HKB, GOA, параметры или пороги.

## Сверка актуального ядра

`multidimensional=c2d738dc179d8250ae8279f18220e4b5937a0f83`, Blue parent `84fd27995e4355244db7cf1582ca7afd8463912f`. После общего `3cc645e` проверены Git blob SHA всех 43 изменённых/добавленных путей: **43/43 идентичны** (`UPSTREAM_SYNC.json`). Нативный пакет текущего upstream — 260 Python-файлов; все локальные 260 проверены на точные Git blob SHA (`RUNTIME_PINS.json`). Первые два опыта используют прежний checkout aa05ed1, все 259 файлов которого совпадают с текущим. Новая геометрическая надстройка NKB3 (`native_geometric_cognition.py`) отсутствует в первом checkout, поэтому зеркальные опыты выполнены на полном 260-файловом текущем пакете. Активный эксперимент вызывает существующий role-aware порт, не NKB3 semantic acquisition. Новые CI проверки NKB260 на shared commit: Tests 53195301443 и Python syntax 53195301426 — success; это не подтверждает языковое обучение. Ask to Test #22: 91 комментарий, без нового запроса.

## Нативный контроль — ранний и поздний режим

4 новых независимых Flat seed (15803, 15809, 15831, 15837), 2 обученные через нативную доставку страницы на каждом; один frozen owner на все диагностические чтения. 50 257 токенов, реальный Cortex/MESH/SLL, 8-тактовое физическое окно, естественный EOS, одна презентация и итоговая проекция. 6 arms: clock, observe, раннее частичное вычитание реального tonic терма λ=.875 до нелинейности D1–D7 (фиксированная гипотеза из предыдущего этапа), proportional и cell-permuted с условно равной суммой, поздний partial после первого префикса 4. Только на текущей положительной авторизованной ролевой доставке; остальная нативная структура и весь learning/path остаются прежними. Измеряем точный pre-latch supra и emitted identity, всю MESH и full-vocab score. Не искусственно изменяем пороги/спайки. Контроль observer побитово совпал с clock; поздний префикс 8/8 точен. Состояние/owner/memory полностью восстановлены каждый раз. Первый физический переход с равной суммой учитывается только если до него все общие слоты имеют abs err≤1e−5. Сравнение со stock **не** равнодозовое; даже при условно согласованной сумме между lower arms последующая динамика может изменить cross-arm дозу HKB. Нет вывода о стандартной физиологической энергии по одному среднему ATP.

| Показатель | Same/mixed (15803/09) | Зеркальные mixed/mixed (15831/37) |
|---|---:|---:|
| Фактические тики Flat |296|296|
| Прямые точные HKB→basal доставки |240|288|
| Full-vocab eventful окна |24|24|
| Пустой EOS/правильный контент |24/0|24/0|
| Изменённых spike identities, early partial vs observe |503|673|
| early proportional vs observe |503|666|
| late partial vs observe |268|76|
| early partial vs proportional |0|13|
| early partial vs permuted |18|36|

Общие 592 Flat тика (112 acquisition, 480 diagnostic), 528/528 прямых фактических доставок, 0 fallback/deferred, 48/48 eventful но пустой EOS, 0 content, 0 фактических Ca²⁺ плато. Ни у одного сравнения не сменился победитель full-vocab. Два первых seed полностью воспроизводят early partial эффект через proportional; никакой интерпретационной прибавки. В зеркальном panel первый seed опять повторяет нулевую разницу, второй — 13 отличающихся событий vs proportional, первые различия в обоих case на равной локальной массе, но далее HKB dose не проходит strict tolerance. У 15837 небольшая специфичность возможна; это не доказательство семантики или превосходства. Ранний режим существенно изменяет физическую динамику, не всегда увеличивая число спайков. В исходном same/mixed panel разные активные zone slots у 15803 создают сильный конфаунд: early role-contrast 103 cells совпадает с proportional и permuted. Не считать его различением роли.

Зеркально переставленные source-addressed object/relation/context (два mixed leases) обеспечили одинаковые участки доставки clock×zone на обоих seed. **Но HKB амплитуды не совпадают 0/2** даже при той же топологии. Для 15831 отличия spike identity нулевые у всех arms. Для 15837 early partial 7 отличающихся spike identities между зеркалами, proportional 4, permuted 3, observe/late 0; MESH L2 сумму 1.0208 против 0.5362/0.4541. Это осторожный односидовый физический сигнал, без строгого равенства дозы источника. Не квалифицировано для включения. Следующий физический контроль: **изолировать ролевой сигнал при одинаковых реальных амплитудах HKB и одинаковом временном маршруте**, затем оценивать смысл только на квалифицированном отвечающем receiver. Не выдавать изменившиеся scores за ответ.

## Калибровка только по наблюдаемой физиологии (component)

Две офлайн абляции на настоящих `GenesisSynapse`, `DendriticTree`, `USNeuronPool`, `CorticalSynapticMesh` и ранее записанных basal волнах. 4 fresh component seeds 15811/17/23/29, tone 1.5 и диагностический 4.0, FIT/CAL/HELD source disjoint, никаких правильных токенов или меток пары. Выбор из фиксированной решётки λ по 90–110% общей активности и ≥90% сохранённых eventful windows на FIT и CAL; выбирается максимальная допустимая λ. Phase variant дополнительно требует такой envelope для каждого такта, нулевая исходная активность — нулевая кандидатная. Одна и та же решётка и seed, фазовая проверка как отдельная абляция, не оценка семантики. 

| tone | λ aggregate | λ phase | HELD post spikes: stock / aggregate / phase | HELD Mesh contrast: fixed .875 partial / prop / sham |
|---|---:|---:|---:|---:|
|1.5|.75|.25|3072 / 5146 / 3072|7/24 / 6/24 / 6/24|
|4.0|.25|0|6144 / 5366 / 6144|0/24 / 0/24 / 2/24|

Обе adaptive версии дали 0/24 различий MESH в каждом tone. Наблюдаемая суммарная активность может маскировать перенос спайков между фазами окна (HELD post +67.5% у aggregate1.5). Phase constraint отказывается от чрезмерного изменения и сохраняет именно post count на held, но не усиливает различимость. Это полезный **guard**, не новая политика чтения. Никаких заявлений о native gain; текущий fixed .875 даёт 7/24 против sham6/24, слабое отличие. 26 624 actual component-sample ticks на каждой офлайн абляции, 53 248 суммарно, повторённые контрольные/калибровочные экспозиции считаются фактическим compute, но не независимыми данными и не Flat ticks. Первый exploratory aggregate run исключён из этих totals. 6/6 focused regressions.

## Воспроизведение

Текущий Blue checkout; для original можно использовать старый aa05ed1 checkout с 259 exact Python файлами. Два оригинальных JSON записаны до добавления поля `panel`; verifier по умолчанию original. `compose` зеркального lease не меняет bank/context; только добавленный второй panel использует его. Tokenizer assets pin в runner. Архивы lossless xz, не содержат private owner checkpoint, веса или raw per-cell данные. Действительные scores сохранены только как агрегаты/хеши. CPU Torch, CUDA absent.

```bash
P=experiments/knowledge_core_unification
Q=$P/blue_phase_safe_working_point
PREV=$P/blue_adaptive_synaptic_readout
C=$P/blue_causal_temporal_integration
S=$P/blue_physiological_susceptibility
export PYTHONPATH="$PWD:$PWD/$PREV/component:$PWD/$PREV/role_window:$PWD/$PREV/bridge:$PWD/$PREV/temporal_relational:$PWD/$C/native:$PWD/$S/native:$PWD/$S/component"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s "$Q" -p 'test_*.py' -v
for seed in 15803 15809; do python "$Q/native_workpoint.py" "$PWD" --panel original --seed "$seed" --output "/tmp/$seed.json"; done
for seed in 15831 15837; do python "$Q/native_workpoint.py" "$PWD" --panel mirrored --seed "$seed" --output "/tmp/$seed.json"; done
python "$Q/calibrated_operating_point.py" "$P/blue_single_physical_window/receipts" --output /tmp/calibrated_v2.json
python "$Q/calibrated_operating_point.py" "$P/blue_single_physical_window/receipts" --phase --output /tmp/phase.json
python "$Q/verify.py" "$Q" --output /tmp/blue-working-point-metrics.json
cmp /tmp/blue-working-point-metrics.json "$Q/METRICS.json"
```

Run `(cd "$Q" && sha256sum -c PUBLICATION_SHA256SUMS)` for publication manifest. A separate exact hash file `RAW_SHA256SUMS` verifies decompressed aggregate JSON. No default, main, multidimensional, external HKB or actual receiver training changes. 
