# BLUE — Conserved temporal signatures, independent clock/cycle channels

**Статус:** компонентный кандидат, не интеграция в организм. Ноль новых native ticks, ноль вызовов декодера, ноль обучения native receiver. Никаких изменений GOA/HKB/ZAP/lease/decoder. Архив — физические receipts из Blue dabe735 (`blue_wave_release/receipts`), checkout `f1ecf8d7dc31b2fcd125f223ab84ad3a0280f9c3`; текущие upstream NKB/RACR данные не заменяют квалифицированный receiver. Ветка не менялась в этом эксперименте.

## Механизм

Ранее H4 closed cubic circulation `Σ a*b*(b-a)` обнаруживала порядок, невидимый моментам 0–3, но была нулём на 4/6 архивных физических пар, включая случаи с двумя уровнями. Причинное последовательное считывание одной 64D проекции не должно искусственно добавлять событие, чтобы ненулевой цикл возник. Добавлен независимый ориентированный clock lift: `clock=Σ_t ((2t+1)/T-1) q[t,2]`, где `q[t]` — сумма H4-проекций фактических зон в том же физическом тике. Коэффициент фиксируется реальным номером тика внутри окна. Это центрированный временной момент, эквивалентный дискретной ориентированной площади между временем и амплитудой с поправкой за концы, **не** новая физическая траектория или learned operation. Роль: `Σ_t (1+0.5 clock_t) Σ_z sign(role[t,z]) H4(x)[3]`, где код роли допускается только при наблюдаемом прямом доставленном lane. Fallback в ролевом канале нейтрален; в остальных сохраняется фактический сигнал. Поступившая амплитуда не умножается повторно на записанный вес.

Четыре компонента `orthogonal_split`, всего 64 FP64 scalars:

1. 16D `DC + .5 EMA` (EMA с коэффициентом .72; отдельные DC/EMA теряют самостоятельную доступность — явный tradeoff).
2. 16D clock lift, сохраняющий ориентацию физического времени при нулевой циркуляции.
3. 16D closed cubic local cycle из поздней половины того же окна; нормирование по наблюдаемому range², с математическим endpoint correction, не физическим последним→первым событием.
4. 16D role-local DC/clock, роль привязана к фактическому lane; нет целевого ответа, скрытой роли, синтезированной CA3.

H4 mixing 128 add/sub per zone — четыре ортогонально смешанные 16D группы. Термин «orthogonal» относится к компактным H4 группам и раздельным каналам, а не утверждает линейную независимость всех реальных представлений. Это не инъективное отображение общего 64D×T×Z пространства. Положительное масштабирование сохраняется выше численного epsilon. Сама циклическая компонента сохраняет sign при обращении; clock фиксирует начало, а совместная проекция не циклически инвариантна.

`Conserved.add` принимает только точный monotonically increasing tick, owner/source/revision, finite frame, и явно присутствующий `Lane` (source, record, kind, direct role ID, original/applied weight). Абсолютно отсутствующий lane разрешён только как явный absent с нулевым сигналом и нулевыми весами. Неизвестный/отсутствующий provenance, foreign source, подмена fallback role, повтор/пропуск, неполное окно отвергаются. Same-tick зоны не получают фиктивного причинного порядка. Модуль математический: не аутентифицирует role сам, не создаёт/проверяет lease; proof доставки и допустимость геометрии остаются в native verifier. Stream хранит только аккумуляторы и текущие extrema/endpoints, а исходные provenance/weights остаются у владельца окна. Не является разрешением читать новую область HKB.

## Четыре независимых синтетических панели

Во всех стадиях восемь независимых seeded геометрий/owners. Внутри каждой: источники FIT 0/1, CAL 2/3, HELD 4/5, SHIFT 6/7; CYCLIC 8/9 исключительно T16. FIT-only standardizer128 scalars; одинаковый 65-param probe (64 weights, bias), regularization выбирается только CAL. Каждая test cell 256 rows/128 pairs. Отдельная модель для каждого seeded owner/task, **не** zero-shot transfer на новый owner. Нет целей на входе операторов. Синтетические orientation labels не являются знаниями/словами.

A — seeds28703…28751: простое `cycle + .5 clock` в одном блоке вернуло exact-zero 100/99.61%, но разрушило T16 moment-null 53.52/56.25/51.95% vs cycle100/100/100. Нельзя смешивать преждевременно.

B — seeds28801…28859: hard selector `norm(cycle)>1e-8 * norm(range)` сохраняет cycle на T8/T16 (100% все), иначе clock. Exact-zero 99.61/99.22% vs cycle-only79.30/75.39. Раздельное `EMA+.5 clock` оставляет сильный cycle, но exact-zero 80.08/80.08. Суммирование clock с EMA тоже может маскировать сигнал.

C — seeds28901…28949: тест near-zero устойчивости. При парном общем шуме late-half σ .001–.005 FIT/CAL, .002/.01 HELD, .025/.05 SHIFT, hard selector падает до 76.95/70.31% против moment4 100/99.22%; новый фиксированный ratio .03 даёт 85.55/75.78%; soft transition [.01,.05] 87.11/73.05%. Все три хорошо проходят exact-zero и finite difference. Нулевой цикл нельзя считать устойчивым признаком выбора. Эти пороги не рекомендованы как native gate.

D — отдельные seeds29009,29017,29021,29023,29027,29033,29059,29063. Вместо hard/soft выбора сохраняем оба канала. Mixed T16 объединяет в одной модели и одних источниках alternating noisy two-level и высокопорядковый finite-difference с одним направлением в мире; HELD/SHIFT новые источники и variation. При σ=.03 в shifted mixed panel и σ=.025/.05 near-zero panel смешивание не достигает 100%: отрицательные случаи сохранены.

| Панель | prior moment4 | prior random4 | cycle H4 | symmetric split | orthogonal_split |
|---|---:|---:|---:|---:|---:|
| T8 HELD / SHIFT | 50 / 50 | 100 / 99.22 | 100 / 100 | 50 / 50 | **100 / 100** |
| T16 HELD / SHIFT / CYCLIC | 50 / 50 / 50 | 95.31 / 64.84 / 46.88 | 100 / 100 / 100 | 50 / 50 / 50 | **100 / 100 / 100** |
| role binding | 50 / 50 | 50 / 50 | 99.22 / 96.88 | 99.22 / 96.88 | **99.22 / 96.88** |
| exact two-level | 100 / 100 | 100 / 100 | 71.09 / 74.22 | 76.17 / 77.73 | 100 / 99.61 |
| noisy two-level | 100 / 99.61 | 100 / 100 | 71.09 / 65.62 | 75.78 / 82.03 | 100 / 94.14 |
| mixed temporal 16 | 75 / 75 | 64.06 / 55.47 | 91.02 / 79.69 | 62.11 / 62.89 | **100 / 89.84** |

Accuracy percentages. Mixed both-correct pairs: orthogonal_split 128/128 HELD, 103/128 SHIFT vs cycle H4 105/128, 77/128; prior moment 64/128,64/128; matched symmetric 31/128,33/128. Neither noisy panel nor role task proves superior to best dedicated prior. Prior role-context 96.09/96.88 on D, 99.22/100 on B where candidate 96.88/98.44; no universal role superiority. All methods fail to establish native behavior.

Matched symmetric controls use abs(t) and abs(edge-difference) plus extra absolute-value operations, same vector multiplies/adds/width/probe. `orthogonal_permuted` exact fixed coordinate permutation preserves entire L2 norm and gets identical scores: this is an equivariance/norm-matched **control, not information-destroying sham**; it cannot establish a semantic effect. Only signed/symmetric comparison in synthetic order panels isolates direction as intended. No equal-cost claim across prior linear and nonlinear families.

## Фактический архив: six historical paired first-token windows

Archive extracts exactly restored previous verified grounded arrays `mesh mass × actual afferent`; separate numerical tape `mesh mass × measured actual_delta`. 3 owners 13253,13259,13261, 6 pairs, 192 verified positive-dose lane deliveries (96 explicit direct,96 source fallback). For each direct lane use source/record/role/weights from original physical receipt, not first-wave metadata. No exact CA3 vector available, no hash-to-context conversion.

| owner/case | prev cycle H4 block L2 | new separate clock L2 | retained cycle block L2 |
|---|---:|---:|---:|
| 13253/0 | 0 | 0.00020146 | 0 |
| 13253/1 | 0 | 0.00053829 | 0 |
| 13259/0 | 0 | 0.00075371 | 0 |
| 13259/1 | 0 | 0.00123503 | 0 |
| 13261/0 | 0.00008968 | 0.00185163 | 0.00008968 |
| 13261/1 | 0.00004518 | 0.00109877 | 0.00004518 |

These are **actual paired arm contrasts** in detached arithmetic on archived snapshots, not synthetic replayed physical counterfactuals. On 4/6 the separate clock registers nonzero contrast even though the cycle block remains exactly zero; on 2/6 retains exact cycle contrasts. Symmetric clock gives identical block L2 on these six physical contrasts, hence **no directional specificity on actual pairs**. Prior random4 also nonzero, often larger: these magnitudes are not a quality metric. No inference about correctness, token generation, EOS or semantic causality. Native receiver remains unqualified; previous actual full-vocab outputs can be empty EOS. Never add a physical wave merely to force nonzero statistics.

## Budget

All readouts 64D, same downstream probe, not wider decoder. Orthogonal_split numerical persistent state 1152B (512 accumulator, 512 endpoints/extrema,128 clock), immutable role table768B; archived 8×2×64 FP64 tape8192B (7.1×), T16 tape16384B (14.2×). Full tape comparison excludes provenance strings and caller-owned receipt storage, and transient frame allocation. Old cycle numeric state1024B; candidate +128B. New T8/Z2 vector ops: 2080 products,3360 add/sub,80 divides incl final64; T16: 4128 products,6688 add/sub,80 divides; scalar per tick arithmetic separate. Correct old H4 accounting to include observed role mask products and final output scaling: T8 old1808 products,3088 add/sub,80 divisions; T16 old3600 products,6160 add/sub,80 divisions. Thus products increase ~15%, add/sub~8.8%/~8.6%, not free. Original historical baseline receipts retain their older convention; `update_accounting.py` corrects candidate metadata only.

Stage D measured CPU elapsed encoding cumulative across full worlds/methods, not controlled latency benchmark: orthogonal_split ~4.95s vs cycle H4~4.56s, prior vectorized moment4~0.277s; Python stream overhead dominates, recording order differs. No GPU, energy, physical tick speed claim. Cost of provenance validation, hashing, temporary arrays, actual MESH physiology excluded from kernel counts.

## Reproduction

Run in parent containing `blue_causal_temporal_math`, `blue_temporal_relational`, `blue_wave_release`, and `blue_wave_checkout` with actual dependencies (NumPy; torch for archive). Existing archived data remains owned by previous Blue release. Environment `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.

```sh
python -B blue_conserved_temporal/run.py synthetic --initial
python -B blue_conserved_temporal/run.py synthetic
python -B blue_conserved_temporal/run.py synthetic --stress
python -B blue_conserved_temporal/run.py synthetic --split
PYTHONPATH="$PWD/blue_wave_deps:$PWD/blue_wave_checkout" python -B blue_conserved_temporal/run.py archive
PYTHONPATH="$PWD/blue_causal_temporal_math" python -B blue_conserved_temporal/update_accounting.py
(cd blue_conserved_temporal && python -B -m unittest -v test_conserved.py)
```

7/7 regression tests including malformed provenance, lane scope and closed state, global ×.5 behavior, exact zero cycle/clock fallback, independent materialized-batch reference for hybrid and split (atol1e-14), same-tick lane serialization invariance. JSON receipts include every seeded split/parameter/score and timing. SHA manifest covers exact files. Wall timings may vary on rerun.

**Recommendation:** retain separate clock/cycle, not hard selector or additive mixture; prototype only at experimentally gated component boundary. Next native comparison with identical authorized lease/actual physical windows and qualified checkpoint: separate vs previous cycle-only/moment/sham, matched actual energy/ticks and parameter budget, learned MESH/SLL continuity across same-first-token different continuation plus retention/EOS. No semantic qualification until then.
