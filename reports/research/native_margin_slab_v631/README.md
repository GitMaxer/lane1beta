# V631 — допустимое направление вместо обнуления совместного шага

**Статус:** research-only opt-in implementation; 18 целевых математических/локальных тестов прошли, нативный paired пилот на 6295 запущен. На этом checkpoint результатов native V631 ещё нет. V630 на двух seed: mixed B4/36→9/36 при A24/24, но только одна reserve form; mixed 44/120 proposal scales =0. Не изменены main/default runtime.

## Механизм

Фиксируется inventory предложенных коэффициентов target/rival/EOS из того же native credit и того же waterfill, что raw comparator. Для каждого защищённого source row i все конкуренты сводятся к точному скалярному интервалу допустимых проекций t_i = x_i^T d:
- если delta_alpha = alpha_y - alpha_c положительна, t_i >= -slack/delta_alpha;
- если отрицательна, t_i <= slack/(-delta_alpha).
Неизменяемые конкуренты имеют общий коэффициент 0, их максимум достаточен без top-k аппроксимации. Для активных конфликтующих строк (t вне нулевого bound) консервативная проекция на nullspace только этих строк, затем feasible interpolation из известного допустимого reference. Reference nullspace строится по полному guard inventory, включая actual dynamic traces в mixed; при нулевом residual reference=0. L2 radius отдельно фиксируется равным V630 wide-null residual budget, поэтому нулевой reference не вынуждает radius=0.

Raw, slab и полный допустимый reference сравниваются *до записи* только по текущему действительному обучающему credit target, физическому read и фиксированным старым floors; нет reserve/heldout answers. Все кандидаты используют тот же coefficient inventory. Lexicographic objective: отдельно capped content и role margin sum, затем worst gap (STOP — capped role gap, затем role gap). Actual full-vocab rounded guard и source-radius ограничения повторно проверяются атомарно. Preview mismatch вызывает rollback touched columns, score cache/counters и отказ. Нулевое направление — честный no-write. Это консервативный search, не доказанный optimum.

## Пилот

Seed 6295, уже прошедший исходный A gate V629 на свежем B inventory, но B mixed stock 0/18. Три arms exact, raw coupled_1 и slab_1 от одного recovered owner/source memory/initial W/52 source traces, одинаковые replay visits, no inference hook or target routing. V629 exact parity проверяется независимо. Training-only direction previews; резервные формы — только оценка. Контрольная точка V630 и первичные источники: [V630](../native_coupled_margin_v630/README.md), [NEXT_RESEARCH](../native_coupled_margin_v630/NEXT_RESEARCH.md).

18 checks including full interval vs brute force, true budget with zero reference, dynamic full-source inventory, feasible projection, rounded preview parity, fail-closed writes. Синтетика/математика не считается нативным качеством.
