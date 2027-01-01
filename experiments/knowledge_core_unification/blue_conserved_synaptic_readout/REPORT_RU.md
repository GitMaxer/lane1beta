# BLUE — Conserved Synaptic Readout & Orthogonal Temporal Integration

Blue parent `3ea539363a54059f779e6cc888747f90f5338864`; actual physical runtime pin `aa05ed1a466d3bafdaa805b7366ef921a59d864a`. Shared current NKB-3 `3cc645e23753860629d31004186017ea1bd9859e` adds only new opt-in source and public reports/aggregate, no changes to tested old Flat/Column/core mechanisms. Blue synchronizes those 14 changed public paths; no writes to shared, main, HKB Ultimate, other branches. No upstream checkpoint access or repeated Y575 qualification.

## 1. Главная физическая проверка: exact conserved local conductance

Реализация после первого настоящего positive leased role delivery в **том же одном физическом окне**; штатная DendriticTree.step рассчитывает g_tree, затем изменяется только распределение возвращённой положительной проводимости между существующими клетками, без изменения суммарного возбуждения, порога, тика, химии, весов, CA3, ZAP или HKB. Native Pyr.step вызывается штатно; наблюдаются действительные pre-reset comparator, spikes, final_source, MESH и full scores. Static first-wave, temporal recent rank, permuted rank — одинаковая допустимая масса переноса на том же состоянии, strong no-op ordinary clock. Сначала одна пара клеток, затем усиленная **16 непересекающихся пар**. Общий per-column cap и ≤15% donor per cell; FP32 representable transfers с точным FP64 sum, no additional excitation. Все назначенные контроли оставлены.

| Механизм | Single pair | 16 disjoint pairs |
|---|---:|---:|
| Fresh independent Flat seeds |15611,15613|15617,15619|
| Реальные физические CPU ticks |256|256|
| Full-vocab eventful windows |20/20|20/20|
| Clock/no-op/first-prefix parity |4/4|4/4|
| Exact direct basal joins |160/160|200/200|
| Положительные qualified intervention slots / arm |16|20|
| Exact in-arm local mass, all post slots / arm |32/32|32/32|
| Перенесённая масса temporal / static |5.339772/5.339772|147.264104/147.264104|
| Strict cross-run total + positive (ordinal) transfer temporal/static |14/16|12/20|
| Strict cross-run corresponding temporal/permuted |15/16|12/20|
| Actual Pyr basal and pre-reset margin changed |16/16|20/20|
| Actual apical changed |0|0|
| Изменение comparator counts/spike cells |0|0|
| Содержательные правильные ответы |0/20|0/20|

**Итог 512 реальных новых Flat ticks** (112 acquisition, 400 eval), четыре новых owners, 40/40 full vocab and natural immediate empty EOS. 360/360 actual basal joins, 0 fallback/deferred, exact state restore. Multi-pair увеличил общую переносимую массу примерно в 27.6 раза в этом сравнении разных fresh cohorts (не парное сравнение эффективности между архитектурами), но **ни одного нового спайкового события**; actual comparator изменяет непрерывный margin, а spike counts/identity сохраняются. Все четыре single queries имеют bitwise identical score winners и scores; multi scores расходятся только FP32 округлениями (max≤1.79e-7), same argmax. Cross-run strict matched subset указан отдельно: при последующем физическом изменении не навязывали дозу другому owner/arm; full-arm matching не гарантирован.

Таким образом, отсутствие различимых спайковых событий не объясняется только тем, что первоначальное одно-парное перераспределение было слишком малым. Это ограниченные g_tree interventions на реально существующем physical path и неприведённых к семантическому ответу владельцах, не универсальная невозможность. Без qualified receiver нельзя утверждать semantic improvement. [Single pair](native/REPORT_RU.md) · [Multi-pair](multi/REPORT_RU.md).

## 2. Temporal — Orthogonal Split вместо хрупкого переключателя

Предыдущий 64D cycle-skew давал нулевой cycle block на 4/6 архивных полно-вокабулярных парах. Простая сумма cycle+clock маскирует сильный cycle, hard/soft selector ломается от небольшого шума. Новая 64D раздельная компоновка `DC+.5EMA | clock | cycle | role`; внешняя размерность не меняется. 4×8 fresh synthetic worlds (разные стадии, не объединять в один benchmark); финальный orthogonal split на едином mixed T16 profile **100% HELD/89.84% SHIFT** против H4 cycle91.02/79.69, prior moment75/75, signed-vs-symmetric62.11/62.89. 128/128 обе стороны правильны на HELD, 103/128 SHIFT, цикл 105/128 и77/128. На null8/null16 сохранено 100% including cyclic. Noisy two-level SHIFT94.14% хуже prior moment99.61/strong random100. Role96.88% SHIFT не превосходит prior. На 4/6 исторических pair новый clock nonzero 2.01e-4…1.235e-3, 2/6 cycle contrast сохранён точно; matched symmetric actual contrast norms те же, т.е. directional usefulness не доказана. 1152B streaming state (+128B), ~15% больше products/~8.8% adds, measured Python slower, не speedup. Этот математический кандидат сохраняет разные структуры без смешивания, но не создано нового native event or decoder. [Temporal отчёт](temporal/REPORT_RU.md).

## 3. Physiological branch competition и MESH информационный предел

На 6 свежих компонентных seed actual co-located Synapse/D1–D7/USNeuronPool/MESH, исходные измеренные FF афференты и одинаковая зарегистрированная tonic challenge сетка. Local energy/refractory admissible support и прошлый actual comparator margin, branch-specific timing, shared feasible L2 and no extra conductance. **59 520 component-sample ticks** отдельно от Flat. Gated slope 53 first changed comparator/spike события при строгом per-tick mass match до первой развилки, но permuted sham тоже53, sensitivity-only74. Изменённые spike события не равны информации: MESH distinct held pair×tone stock23/360, static29, gated slope27, permuted25. Не квалифицировано превосходство.

Отдельный read-only аудит 52 earlier native MESH comparator pairs, из них 12 полно-вокабулярных: **0/12 material actual frame/local-spike/source-tag differences**, все 8 same-width integrators дают 0/12; 7/52 actual materially different pairs различают и штатный final, и все кандидаты. В detached interior-order control fixed final/mean 0/52, EMA/clock52/52, direct-only46/52, naive path0. Zonal tag encoding отличает tag swap, но matched sham тоже. Это доказывает только сохранение наблюдаемой временной структуры; когда native event stream не различает вход, интегратор MESH не может восстановить отсутствующий сигнал. [Component и MESH отчёт](component/REPORT_RU.md).

## 4. NKB3 — независимая совместимость и следующий learning bottleneck

Exact source pinned Blue diagnostic wrapper над actual `GeometricKnowledgePort/NKB2GeometryPort.open` и собственным role-prefix observer. 7 new +6 original Blue regressions: source/weight invalid refused, exact schema, dormant role not forced, no qualified action. `GeometricKnowledgePort` не является ещё свободным factual source и не выдаёт право на исполнительное чтение. Никаких новых store или внешних decoder.

Public NKB3 aggregate audit (9 arms: 6 fresh, 3 cold): все `w_apical_gate`, `w_branch_cascade`, fast recurrent остаются без изменений в обеих зонах (6/19 tensors), тогда как dSyn128 cells changed, SLL projector ≈25.91–25.92 млн changed elements. Доли L2 и количества не доказывают причинность и зависят от ширины тензоров. В cold pilot исходный chart-on 4/4, carrier-off 1/2, после native teacher genuine/observe/Gram-sham все 0/2 typed и 0/2 chart-retention при правильном first token/EOS. Для свежих owners 0/2 complete даже до old gate. Общее доказательство — геометрия может влиять на native plasticity, но не приобретается автономный смысловой результат. Upstream owner/checkpoint по-прежнему не qualified для Blue (нет carrier-independent acquired memory distinct continuation and retention). [Contract и аудит](contract/REPORT_RU.md).

## Следующий наиболее перспективный шаг

**Не продолжать увеличивать возбуждение.** Полученные строго отрицательные single/multi read-only controls в Flat показывают, что даже многоклеточное перераспределение существующего g_tree не гарантирует прохождение семантического различия через физиологический порог. При появлении реально отвечающего, точно восстановимого организма следующий квалификационный эксперимент — разделить первый/следующие токены, локальное phase/role-conditioned credit при неизменной factual memory, сравнить protected learning при равной фактической дозе/числе обновлений. Проверить способность собственных локальных синапсов освоить связь между типизированным резонансом, изменённым comparator и правильным естественным продолжением с retention старого. Orthogonal Split остаётся диагностикой до этого gate. No production activation; не раздувать ASAP по синтетическим scores и не дублировать работу NKB3.

36/36 focused tests в публикационном layout, включая 6 уже существовавших Blue bridge tests. Native 512, component 59 520 — **отдельные** счётчики; архивации не новые физические прогоны. CPU only, CUDA unavailable. Ask to Test #22 unchanged (91 comments). Исходные private checkpoints/weights отсутствуют в публикации; только authored safe fixture aggregate receipts, code, tests, report. [Воспроизведение](REPRO_RU.md).
