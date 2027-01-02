# BLUE — Causal Temporal Math: контрпримеры моментов, направленная циркуляция и H4

**Статус:** отделённый исследовательский readout 64D, не подключён к native MESH/SLL/W, GOA/NKB/HKB и ASAP не меняются. Новых нативных физических тиков **0**. Физические ленты взяты из собственного ранее опубликованного Blue dabe735 (`blue_single_physical_window`, native tree f1ecf8d7dc31b2fcd125f223ab84ad3a0280f9c3). Новый обученный receiver не заявляется. Все результаты по классификации — контролируемые синтетические компоненты, а не семантическая генерация.

## 1. Почему 4 компактных момента недостаточны

В старом 4×16D partition координата p[16] =55 участвует только в линейном моменте. При одинаковой первой волне и последующих 4 тактах с ε×[1,−3,3,−1] либо обращённом порядке суммы и линейные моменты точно совпадают (целочисленные moments 0,1,2 равны 0; третий −6 / +6, но эта координата к нему не относится). Native normalized sum также не отличает. В 16-тактном примере с одинаковой первой половиной, последние 8 тактов [0,0,−1,5,−10,10,−5,1] vs reverse — конечная пятая разность, **все moments 0–3 равны нулю**, не только в одной координатной группе. Любое фиксированное линейное пространственное смешивание не устраняет второй временной nullspace. В вычисленном fixture с ε=.125 разница old moment4 6.94e−18 (FP64 порядок суммирования), mixed moment 3.63e−18 при T16. Никакого обещания инъективности 64D compression.

Первый новый слой `causal_mixer.py` — фиксированное ортогональное H64 Walsh mixing перед четырьмя 16D ветвями, каждая исходная координата участвует во всех ветвях (не только присвоенный ей один момент). `mixed_moment` действительно различает 8-tick partition null (L2 .00425), но всё равно слеп к T16 полному moment null. Далее проверены linear EMA/mixed_decay, bounded nonlinear gate controlling previous state (`gated_state`) и равной арифметики gate controlling current input (`gated_input`), role-null и фиксированный role-shuffle, локальные лаговые signed products vs static within-tick matched sham. `innovation_gated` применяет гейт к causal first difference, matched `innovation_input` к тому же difference. Никаких ответов, токенов, labels, decoder score или скрытых CA3 в readout не подаются. Ролевой label — только observed typed lane; неизвестный/fallback даёт 0 в role channel.

`ClockScope` связывает owner/source/revision/start/tick cap; принимает только текущий реальный завершённый numeric frame, строго в физическом порядке, один `finish` после полного объявленного бюджета (не native Window.finish). В одном тике зоны складываются без причинной зависимости от порядка сериализации. Отдельная роль provenance остаётся у исходного иммутабельного receipt; string scope не даёт authority и не является security boundary. Опыт фиксированной глубины 1..32 тактов, ≤64 зон, fixed half-window, не адаптивный ASAP. Все выходы 64D; обучаемых параметров в projection нет.

## 2. Stage A: отрицательный контроль устойчивости

Восемь свежих seeded worlds 28301…28327, по два независимых source groups на FIT/CAL/HELD/SHIFT; каждый split имеет 32 строки/16 пар на world, итого 256 HELD и отдельно 256 SHIFT, 128 целевых контрфактических пар каждого probe. Ровно одинаковый 65-параметрический FIT-only ridge probe +128 scalars input standardizer, CAL выбирает только λ из общей сетки; raw HELD не использован для fitting. Два temporal fixture имеют exact same sum и same first half, amplitude/направление варьируют по source; отдельный role fixture имеет одинаковые численные x и одинаковый histogram наблюдаемых ролей, но меняется role-to-content binding. SHIFT меняет source, амплитуду; T16 также сдвигает поддержку пятой разности внутри последних 8 тактов, сохраняя null moments. Сильные контрольные readout из предыдущего Blue без изменений.

| Stage A (HELD / SHIFT exact row %) | 8-tick null | 16-tick null | Role binding |
|---|---:|---:|---:|
| old moment4 |50/50|50/50|50/50|
| old random4 |100/99.61|95.31/62.89|50/50|
| innovation_gated |99.61/99.61|95.31/58.59|92.97/98.44|
| innovation_input matched |99.22/98.44|94.53/53.12|94.14/96.48|
| role-null |50/50|51.17/51.17|50/50|
| old role_context |50/50|50/50|98.44/98.44|

Хотя gated arithmetic различает 128/128 численных пар, на T16 при сдвиге не появилось надежного линейного решения. Чувствительность и качество — разные вещи. Направленный lagged bilinear оператор тоже не обобщил high-order shift (48.83%). Это отрицательные результаты, сохранены отдельно в `benchmark_stage_a`.

## 3. Новый механизм: skew cubic circulation с алгебраической границей

В 16D temporal branch, на каждом фактически пройденном соседнем такте второй половины окна, вычисляем по координате локальную направленную форму:

`c(a,b) = a*b*(b-a)`.

Accumulator складывает c по реально наблюдаемым соседям. В конце **один алгебраический endpoint correction** `c(last,first)` из уже известной первой и последней величин, не новый физический переход, не loop в MESH и не синтетическая frame. Закрытая сумма математически:
- при перестановке направления всей последовательности меняет знак;
- при cyclical rotation инвариантна к выбору origin (сдвиг с постоянным фоном, если последовательность циклически сдвинута);
- при общем сдвиге `a,b -> a+c,b+c` дополнительные `c*(b²−a²)+c²*(b−a)` телескопируют в ноль;
- деление на квадрат observed coordinate range дает degree-one amplitude law для положительного общего масштаба, а не unit normalization. Нет вариации — законный нулевой сигнал. Для `[1,-3,3,-1]` signed circulation −32 / +32; для `[0,0,-1,5,-10,10,-5,1]` −560 / +560 до нормировки. Это структурно отличается от линейных моментов и ловит именно направленность локальных переходов в скалярной амплитуде.

Часть 64D: 16D raw DC; 16D causal EMA сохраняет абсолютную последовательность; 16D closed skew circulation устойчив к сдвигу origin; последние 16D typed role signed DC с прежним observable provenance. Важный tradeoff: closed block сознательно не различает cyclic shifts, и не универсален (например, [1,2,1,2] vs reverse имеют нулевую skew circulation; абсолютный порядок должен оставаться в другом канале). **Не использовать closure как физический event**; это характеристика всей уже завершённой второй волны, одна итоговая проекция. `cycle_abs` заменяет signed difference на absolute difference (реверс-инвариантный control, те же products/addsub/divisions, дополнительная abs операция отдельно посчитана). `open_skew` не имеет endpoint correction, немного дешевле, не выдаётся за точно одинаковые FLOPs. Скалярный локальный оператор нелинеен, но не заявлен как реализованный нативный дендрит.

## 4. Stage B: независимое подтверждение нового оператора

После Stage A не подбирались пороги/коэффициенты на нём: фиксирована аналитическая форма, новые 8 worlds 28501…28541, новые source groups, та же FIT/CAL процедура. Дополнительный полностью независимый CYCLIC split T16: произвольный круговой сдвиг последних 8 тактов (это математическая перестановка в synthetic probe, не восстановленная physical tape; wrap уже не обязан сохранять low-order moments). 256 rows/128 pairs **в каждом** HELD, SHIFT и CYCLIC split. 

| Stage B | T8 HELD / SHIFT % | T16 HELD / SHIFT / CYCLIC % | T16 both-correct pairs (128 each) |
|---|---:|---:|---:|
| old moment4 |50/50|50/50/47.66|0/0/8|
| old random4 |100/99.22|95.70/59.77/55.47|117/65/56|
| innovation_gated |100/96.88|92.97/60.55/50.39|110/33/37|
| directed_lag |56.64/53.52|65.62/53.12/50|44/20/36|
| **cycle_skew** |**100/100**|**100/100/100**|**128/128/128**|
| cycle_abs |50/50.39|50/50/50.78|0/0/4|
| open_skew |98.44/96.88|82.03/83.59/73.44|105/107/94|

Cycle role binding 93.75/93.75% HELD/SHIFT vs previous role_context 100/98.44%; role-specific gain not universal. Closed skew is strong **only for this prospective direction probe**, intentionally built around exact moment nulls; no semantic outcome, no native gain.

## 5. Stage C: вычислительная оптимизация H4 вместо H64, независимое подтверждение

Полная orthogonal H64 six-stage mixing 384 add/sub per zone. Новая orthogonal H4 block mixing across four 16D groups (каждая исходная координата присутствует в каждой из четырёх ветвей, не во всех координатах): 128 add/sub per zone. Простая sign/butterfly арифметика, без обучаемого проектора. 12/12 focused regressions проверяют exact orthogonality, branch support, clock/scope rejects, amplitude law, reversal/shift relation, non-injectivity and canonical streaming/materialized batch parity. Полная H64 и H4 — математически разные representations; не утверждается byte parity между ними.

Fresh Stage C 8 worlds 28601…28619, ни один из A/B не reused. Те же split/paired criteria. T8 у H64 и H4 — 100/100% HELD/SHIFT (128/128 pairs each), prior random также 100/100. T16:

| Stage C | HELD / SHIFT / CYCLIC accuracy % | both correct /128 each |
|---|---:|---:|
| old moments |50/50/50.78|0/0/13|
| old random4 |94.53/65.23/46.48|114/71/47|
| innovation_gated |93.75/59.77/47.66|112/36/34|
| H64 cycle_skew |**100/100/100**|**128/128/128**|
| H4 cycle_skew |**100/100/100**|**128/128/128**|
| H64/H4 symmetric cycle_abs |50/50/49.22|0/0/1|

Role binding H4 92.97/93.75% против H64 96.09/96.09% и prior role_context98.44/98.44%; дешёвая версия не универсально лучше. Внутри outcome-independent cycle family одинаковая размерность, обучаемые probes, projector width, products, add/sub, divisions and extrema; symmetric sham additionally computes abs. Open control costs one fewer edge; no artificial padding. Другие families имеют собственные бюджеты, не заявляем одинаковое compute с исходным simple sum.

| T×Z | cycle H64 products / addsub | cycle H4 products / addsub | divisions |
|---|---:|---:|---:|
| 8×2 |1552 / 7184|1552 / 3088|16|
| 16×2|3088 / 14352|3088 / 6160|16|

H4 removes 256 add/sub per zone (2/3 mixing operations, ≈57% of counted total add/sub), not hardware latency/energy claim. Old moment4 remains cheaper overall. 64 FP64 accumulators 512B; for cycle extra four 16D observed first/last/range extrema buffers 512B, total 1024B numeric persistent per-window state (vs full 8×2×64 FP64 tape 8192B or 16×2×64=16384B); shared fixed role code table 768B; bounded current-frame workspace not measured heap, no new long-term memory and no dropping required physical provenance. All input/tick validation and closure costs explicit in work counts; Python/D2H/physical routing not counted, no pJ claim.

## 6. Реальные исторические ленты: важное отрицательное свидетельство

`archive_replay.py` воссоздаёт existing grounded_trace из ранее проверенных native bytes, **только offline numeric readout**, без нового native decode. Три full-vocab (50 257) owner seed 13253,13259,13261, 6 actual paired first-token windows (4 balanced dose pairs), 192/192 actual basal joins, direct-page96 and explicit fallback96; original CA3 vector отсутствует, хеш не используется как pseudo-vector. Full ground and separate known actual-delta×observed local mass tape; последняя — линейная диагностическая декомпозиция, не изоляция causal current. 15 methods ×4 tapes×6 pairs = **360/360** exact canonical materialized batch parity. Actual owner/source/revision/tick order taken from receipt; no role or source authority inferred.

H64 и H4 **cycle block нулевой на 4/6 фактических пар** (13253 и13259). Только seed13261: H64 cycle norm .00743 / .01051, actual amplitude-arm contrast L2 **8.948e−5 / 4.572e−5**; H4 **8.968e−5 / 4.518e−5**. Это частично достигшая метрики физическая вариативность, не достаточная лексическая причинность. Полный H64 readout mean actual relative-L2 .002756 (не score), остальное может идти через DC/EMA/role. Role permutation detached изменяет role-sensitive readouts, role-null остается exact invariant. Detached array cyclic shift of actual later wave preserves closed skew block exactly; reversal antisymmetry exactly verified, and 0.5 global scale retained. Эти array controls **не** подаются в native; earlier actual decoder outputs были пустые learned EOS, самостоятельной речи не доказано. Не утверждать, что выбор cycle блока улучшил реально правильный ответ.

## 7. Решение

Рекомендовать **H4 cycle-skew** как компактный opt-in numerical candidate local temporal order/interactions, а не заменить готовый W или весь temporal decoder: текущий 64D coordinate semantics уже обучен, equal width ≠ equal representation. Для следующего нативного квалифицированного receiver: same exact restore, only one physical present, same immutable lease and ownership; сначала no-op, затем real within-window ordered input and amplitude matched interventions; одно MESH/SLL projection, natural EOS, diverse lexical suffix pairs and retention; отдельные all-assigned/matched denominators. Если physical wave даёт zero cycle (4/6 сейчас), не искусственно создавать новый проход ради ненулевой метрики. Closed endpoint correction is a mathematical summary, **not** an event that can be delivered to new lane or used as source authority. Механизм сохраняет направление, но не уникальность всех possible trajectories; привязка роли и полная семантическая причинность ещё требуют независимой проверки.

## Воспроизведение

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest -v test_causal_mixer.py
# Stage A/B/C independent seeds and methods, same prior module:
python -B benchmark.py --prior /path/to/blue_temporal_relational --stage a --output /tmp/stage_a.json
python -B benchmark.py --prior /path/to/blue_temporal_relational --stage b --output /tmp/stage_b.json
python -B benchmark.py --prior /path/to/blue_temporal_relational --stage c --output /tmp/stage_c.json
PYTHONPATH=/path/to/pinned_checkout:/path/to/this_dir python -B archive_replay.py \
 --receipts /path/to/blue_single_physical_window/receipts \
 --release /path/to/blue_single_physical_window --prior /path/to/blue_temporal_relational \
 --output /tmp/archive_replay.json
```

Python3.12.16/NumPy2.3.5, actual trace replay Torch2.16.0+cpu. Raw benchmark JSON compressed losslessly; wall times variable, exact identities/shapes/source splits/deterministic metrics in receipts. No private upstream checkpoint/W/raw physiology copied, only aggregate metrics from earlier authorized own physical fixtures. No GitHub writes by this research task.
