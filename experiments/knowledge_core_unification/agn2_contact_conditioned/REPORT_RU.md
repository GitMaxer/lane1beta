# AGN-2 — Contact-conditioned orientation, resonant plasticity, exact paired projection

**Base / scope:** `multidimensional` `8325e886c05e8b71e3806da6f34b66c3790f7a7e`. Точный NKB260 native `ziwago/` tree `429759d639e5603579de767423b84b013635c527`. Все изменения — экспериментальные файлы, opt-in. Не изменены штатные W, пороги, SLL/decoder, ASAP, multi-pass MESH, фазовая защита, GOA upstream defaults, HKB/HKB-Ultimate и main. Изолированные CPU эксперименты; не заявляем CUDA или языковую эффективность. Direct Colab OAuth подтверждён в прежней истории, но старый локальный ключ недоступен текущему executor; подготовлена новая ограниченная авторизация, до её завершения GPU не запускался. Ask to Test #22 — новых запросов не было.

## 0. Закрыта фактическая AGN-1 кампания

[Все четыре CI jobs и contracts SUCCESS](https://github.com/GitMaxer/lane1beta/actions/runs/53197430157); `17817,17819 × full,64` завершены. Независимо скачаны все 4 ZIP, проверены `digest` GitHub и SHA256 ZIP. `local/audit_ci.py` заново проверяет источник, физический clock/route, stock-disabled parity, точные спайки от native zone, per-contact dose, original W и checkpoint rollback; исключает сырые физиологические массивы из выдачи. `local/CI_SUMMARY.json` — агрегаты без raw data. Данные из Actions, не новые compute. **708 фактических интегрированных тиков** (4×177) подтверждены.

| Held по четырём кампаниям | Stock | Flat | Typed | Adaptive |
|---|---:|---:|---:|---:|
| Уникальные первые branch profiles (из 32) |20|32|32|32|
| Уникальные spike trajectories (из 32) |4|4|4|4|
| Same-cue role swaps с различием actual spikes (из 12) |0|0|0|0|
| Фактические held spikes |2048|2048|2048|2048|
| Средний нормированный load |7.165528|7.165526|7.165529|7.165530|
| Средний ATP drop/tick |.001431669|.001431668|.001431669|.001431669|
| Медиана median total ms (cross-run descriptive) |13.739|15.944|16.117|16.013|

4/4 same-state paired flat/typed actual correction doses matched; разные branches, одинаковые somatic spikes. Adaptive 144 actual accepted local updates, 168 GOA observed lane updates на 4 кампаниях, 0 дополнительных role-specific событий; обновления не квалифицированы как причинно полезные. Изменения load/ATP ничтожны, не доказано преимущество по энергии. Tiny CI timings включают overhead instrumentation и отдельных runner, не аппаратный speedup. Цель следующего stage — понять физиологический барьер, не просто увеличивать encoding.

## 1. Новая реальная physical qualification: рабочая точка сомы

[Отчёт](agn2_native/REPORT_RU.md). 2 fresh seed 17903/17909, 2×32 disposable actual Flat, две физиологические конфигурации c_m=.1 (точная HMT14 tiny fixture) и c_m=1 (обычная native capacitance); без подстановки спайков или изменения threshold. 8 held cases ×3 ordinary ticks ×4 arms ×4 panels = **384 новых реальных интегрированных тика**. 32/32 stock/disabled same-state bit-exact, rollback, actual raw 7D projection, g_tree, g_ampa, basal, pre-latch comparator, refractory/down, plateau и emitted zone receipt. 192/192 typed-flat positive matched physical contact doses (max spread1.026e−9). Role swaps 72/72 typed matched positive slots, 0 изменений spike identity. 

| Actual observation | c_m=.1 | c_m=1 |
|---|---:|---:|
| Open negative comparator cells |0|1184|
| Pre-latch supra / supra-refractory |2336 /1312|1232 /288|
| Emitted (из 3072 slots) |1024|944|
| Min positive headroom tiny / min negative standard |32.7256 mV|0.070919 mV|
| Maximum induced Δmargin typed-flat |.0014343 mV|.0041771 mV|
| Changed raw branch, g_tree, actual g_ampa, margin slots |96/96|96/96|
| Negative moved toward threshold / crossed |0 /0|427 /0|
| Changed spike or plateau identity |0|0|

Обычная ёмкость действительно убирает часть fixture saturation, но максимальный физический сдвиг AGN всё ещё ≈17× меньше минимального отрицательного headroom. Во всех сравнениях no actual raw-supra identity change; 0 down-state и 0 Ca²⁺ plateaus, все D1–D7 имеют ненулевую активность. Энергетическое блокирование не подтверждено. Это **соматический порог и недостаточная эффективность маршрута**, не просто ошибка VSA. При c_m=1 реальная глубина диапазона меняется, но структурный 448→64→7 предел (ранее Blue, fixed-W branch path) остаётся. Не менять штатные пороги, не форсировать spike. Large trained receiver и нативный язык не проверены.

## 2. Новый preprojection GOA, oriented к фактической контактной карте

[Подробный отчёт](goa/REPORT_RU.md). Реальная P_b, измеренный W, частичная изометрия и контактное null-space. Rank-two sparse Givens поворот u/h, где u ориентирован в retained row space и h в ker(P), без W writes, round trip и local geometry сохранены. Один контекстный канал строго invariant; одинаковые angle, budget, support, realized norm; FIT A/B, frozen CAL old probe, HELD role combinations, fixed/energy/random/structural/event. 4 ordinary +2 high-input diagnostic stress seeds, **119 296 component sample-ticks /1728 batched actual component steps**, не Flat. Структурный обычный GOA увеличил mean branch pair distinction и branch role probe A 275/960 vs fixed262, energy269; после B 271 vs random270, energy265. Conductance probe structural244/960 vs energy253; old branch retained 227/232. Соматические и MESH различия 0/160. При штатном входе event gate правильно abstains, все окна eventful, plateaus отсутствуют. Отдельный высокоамплитудный stress (не обычная физиология) вызвал локальные plateau differences, но event-confirmed branch learning 129/480 vs event-random132, event-energy132, retained86/90 vs93/93 и88/91. 0/80 actual soma differences. NO-GO для текущей адаптации, не демонстрация языковой семантики.

## 3. Новый локальный contrast-conditioned correction и защита причинного credit

Вместо изменения native W исследованы 64 множителя correction (аналог AGD по форме). `local/contrast_multiplier.py` фиксирует W, native mask, active AGN contacts; dose нормирована к самому слабому легальному correction и одинаковой дозе для ролевых перестановок. Jacobian d(W·δ)/dm выведен с производной нормировки `δ=dose·(x*m)/||x*m||`, проверен центральной конечной разностью. Наблюдаемые paired swaps обучают direction без target токена; controls energy, shuffled source pairing, random, frozen. 12 bounded sparse шагов ≤4 edges, L2 каждого шага=.01, одинаковый cumulative path budget. Отдельный terminal norm match down-only: конечные дельты всех ненулевых arms сжимаются до минимальной наблюдаемой (отдельный контроль, без выбора по HELD). Норма native W не меняется. Source-disjoint A/FIT, CAL, HELD; actual DendriticTree, soma, MESH на 4 fresh seeds 18101/07/21/27. **30 720 component sample-ticks** для окончательной записи, предварительные повторы исключены.

| Arm (конечная L2-норма matched) | Raw branch role probe /768 | Mean raw role pair L2 | Actual spike+MESH pair distinction /128 |
|---|---:|---:|---:|
|Frozen|160|.080649|0|
|Contrast|160|.081123|0|
|Energy|160|.081105|0|
|Shuffled|160|.081126|0|
|Random|160|.080635|0|

Max measured FP32 realized norm error 1.45e−8; magnitude matched but not bitwise. Все пары аналогово различимы, но все 128 held windows/arm имеют одинаковые спайки между ролями, no plateau. Без terminal norm matching contrast/energy/shuffled по 161/768 vs frozen160; не специфический gain. Путь обучения не является нативной AGD и не доказал эффективность. По результату **не включаем**.

`local/event_credit.py` экспериментальный admission для **существующего** `AGDConductance.settle(confirmed=...)`: только завершённая независимая двухseed evidence, causal same state/source/route/clock, actual norm, matched activity counts, shuffled control, protected old, source disjoint, candidate advantage и отсутствие regression, текущий owner parameter digest и предыдущие физические тики. Caller обязан удостоверить происхождение, guard не fabricates evidence. Без подтверждения AGD получает `confirmed=False`, native trust/chemistry/expiry не обходятся. Реальный AGD rejection/replay regression проверяет неизменность параметров. На 12 актуальных native matched role-сравнениях 0 event superiority, identity-difference guard отказывает; no AGD writes, no automatic enable. Положительные synthetic-contract tests проверяют только логику admission, не научное подтверждение.

## 4. Exact paired contact kernel efficiency

`local/contact_pair.py`: opt-in `project_pair` — общая validation/metabolic allowed mask, один offset-bincount на две независимые chart proposals (balanced и pooled-flat), та же per-bin арифметика, budget, stable tie, sign, FP32 rounding и счета. Не меняет математическое число операций на каждую ветвь и сохраняет раздельные контролирующие proposals; no default wiring. 6 свежих seed, density8/64, budgets0/24/64, 128 frames/world, случайно перемежаемый порядок timing. **4608/4608 побитово одинаковых contact-frame pairs**, каждое числовое поле совпало; median ratio old/fused=1.1565 (около 13.5% меньшая latency, 35/36 панели быстрее), final tests 7/7 local. Это CPU kernel wall time, не общее ускорение и не hardware energy. GOA fused identity 64/64 также подтверждена отдельно (full budget unity only, не равный scope с stock validation, не смешивать speed numbers). Ни один механизм по умолчанию не активирован.

## 5. Итог и дальнейший инженерный путь

Текущая барьера не количество 64D координат, а **переход локального геометрического сигнала в физический event** на фоне tonic conductance/threshold/refractory. Tiny point не соответствует чувствительному режиму. Standard c_m помогает открыть динамический диапазон, но существующей AGN поправке не хватает ~17× даже в лучшей доступной отрицательной клетке. Simple local modulation и source orientation влияют на analog contrast, но не квалифицированы как semantic/event gain. Направление: вычислять контактно-условленную восприимчивость в уже допустимом фазовом состоянии, соотносить её с фактически достигнутым headroom, выбирать локальные геометрические направления только если независимый измеренный event contrast и old retention проходят gate. Не увеличивать input gain искусственно и не ослаблять threshold. Больший реальный receiver и независимый GPU прогон — после доступной авторизации. Не дублировать AGD, VSA/GOA, HKB, SLL, ASAP; все экспериментальные улучшения отдельно.

**Решение:** экспериментальные реализации сохранены в `multidimensional` без изменений `ziwago/` и AGN-1 defaults. 15/15 focused regression tests (2 native +6 GOA +7 local), 384 новых actual integrated Flat ticks; 119296+30720 component-sample ticks отдельно, 708 CI verified archive ticks не считать за новый compute. Никаких новых claims native language/EOS или аппаратной энергии.

## Reproduction from current multidimensional checkout

Agent files preserved exact; archived `.xz` are lossless versions of aggregate JSON, not raw tissue. A small isolated import shim connects original AGN-1 package paths (`blue_contact_native/upstream/`) and preceding Blue public fixture helper (only source, in `support/native_contact.py`). No duplicates of AGN-1 tracked files or default edits. From root:

```bash
P=experiments/knowledge_core_unification
Q=$P/agn2_contact_conditioned
WORK=$(mktemp -d)
mkdir -p "$WORK/blue_contact_native/upstream" "$WORK/agn2_native" "$WORK/goa"
cp "$P/adaptive_geometric_neurodynamics/"*.py "$WORK/blue_contact_native/upstream/"
cp "$Q/support/native_contact.py" "$WORK/blue_contact_native/"
cp "$Q/agn2_native/"*.py "$WORK/agn2_native/"
cp "$Q/goa/"*.py "$WORK/goa/"
cp "$Q/goa/FUSED.json" "$WORK/goa/"
export PYTHONPATH="$PWD:$WORK:$PWD/$Q/local:$WORK/goa"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s "$Q/local" -p 'test_*.py' -v
python -m unittest discover -s "$WORK/agn2_native" -p 'test_actual_agn2.py' -v
python -m unittest discover -s "$WORK/goa" -p 'test_goa.py' -v
for p in "$Q/agn2_native/"*.json.xz; do xz -dc "$p" > "$WORK/agn2_native/$(basename "$p" .xz)"; done
for p in "$Q/goa/"*.json.xz; do xz -dc "$p" > "$WORK/goa/$(basename "$p" .xz)"; done
python "$WORK/agn2_native/verify_agn2.py" "$WORK/agn2_native/17903_tiny.json" "$WORK/agn2_native/17903_standard.json" "$WORK/agn2_native/17909_tiny.json" "$WORK/agn2_native/17909_standard.json" --output "$WORK/metrics.json"
cmp "$WORK/metrics.json" "$Q/agn2_native/METRICS.json"
python "$WORK/goa/aggregate.py"
cmp "$WORK/goa/AGGREGATE.json" "$Q/goa/AGGREGATE.json"
python "$Q/local/bench_pair.py" --output "$WORK/pair-bench.json"
python "$Q/local/contrast_multiplier.py" --output "$WORK/multiplier.json"
# Download four AGN-1 Actions artifacts (IDs in audit_ci.py), name 17817-full.zip, etc.
python "$Q/local/audit_ci.py" /path/to/agn2-ci-zips --output "$WORK/ci.json"
cmp "$WORK/ci.json" "$Q/local/CI_SUMMARY.json"
(cd "$Q" && sha256sum -c PUBLICATION_SHA256SUMS)
```

Agent-specific raw aggregate hash lists (`agn2_native/SHA256SUMS`, `goa/SHA256SUMS`) verify original decompressed contents. `RAW_SHA256SUMS` records decoded XZ receipt hashes. Physical source/fixture pins in agent reports. Result wall times are measured, not expected bitwise to repeat. Colab-compatible commands can run on a verified allocated runtime with exact checkout, no private owner checkpoint or raw auth files sent to repository/runtime.
