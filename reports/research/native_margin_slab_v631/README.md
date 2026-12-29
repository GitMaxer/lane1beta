# V631 — допустимое направление вместо обнуления совместного шага

**Статус:** native paired pilot 6295 complete. Research-only, not production release. Нативное ядро/default runtime/main неизменны. V630 на двух seed: mixed B4/36→9/36 при A24/24, но только одна reserve form; mixed 44/120 proposal scales =0. V631 обнаружил отрицательный перенос raw coupled на третьем seed и локально исправил его новым выбором направления.

## Механизм

Фиксируется inventory предложенных коэффициентов target/rival/EOS из того же native credit и того же waterfill, что raw comparator. Для каждого защищённого source row i все конкуренты сводятся к точному скалярному интервалу допустимых проекций t_i = x_i^T d:
- если delta_alpha = alpha_y - alpha_c положительна, t_i >= -slack/delta_alpha;
- если отрицательна, t_i <= slack/(-delta_alpha).
Неизменяемые конкуренты имеют общий коэффициент 0, их максимум достаточен без top-k аппроксимации. Для активных конфликтующих строк (t вне нулевого bound) консервативная проекция на nullspace только этих строк, затем feasible interpolation из известного допустимого reference. Reference nullspace строится по полному guard inventory, включая actual dynamic traces в mixed; при нулевом residual reference=0. L2 radius отдельно фиксируется равным V630 wide-null residual budget, поэтому нулевой reference не вынуждает radius=0.

Raw, slab и полный допустимый reference сравниваются *до записи* только по текущему действительному обучающему credit target, физическому read и фиксированным старым floors; нет reserve/heldout answers. Все кандидаты используют тот же coefficient inventory. Lexicographic objective: отдельно capped content и role margin sum, затем worst gap (STOP — capped role gap, затем role gap). Actual full-vocab rounded guard и source-radius ограничения повторно проверяются атомарно. Preview mismatch вызывает rollback touched columns, score cache/counters и отказ. Нулевое направление — честный no-write. Это консервативный search, не доказанный optimum.

## Пилот

Seed 6295, уже прошедший исходный A gate V629 на свежем B inventory, но B mixed stock 0/18. Три arms exact, raw coupled_1 и slab_1 от одного recovered owner/source memory/initial W/52 source traces, одинаковые replay visits, no inference hook or target routing. V629 exact parity проверяется независимо. Training-only direction previews; резервные формы — только оценка. Контрольная точка V630 и первичные источники: [V630](../native_coupled_margin_v630/README.md), [NEXT_RESEARCH](../native_coupled_margin_v630/NEXT_RESEARCH.md).

18 checks including full interval vs brute force, true budget with zero reference, dynamic full-source inventory, feasible projection, rounded preview parity, fail-closed writes. Синтетика/математика не считается нативным качеством.

## Результат V631, seed6295 (01:47:55–02:04:24 UTC)

| Arm | B4 A/B/U | Mixed A/B/U | Visits | Replay ticks | Mixed zero scale |
|---|---:|---:|---:|---:|---:|
| Exact | 12/0/0 | 12/0/0 | 46 | 533 | n/a |
| Raw coupled | 12/0/0 | 9/0/0 | 46 | 527 | 32/58 |
| Slab adaptive | 12/0/0 | 12/3/1 | 46 | 515 | 7/59 |

Denominators A12, B18, U12. Target-blind dose 0, wide 52/52. Exact W hashes and all raw A/B/U records reproduce V629 stock B4/mixed. Raw retention failure despite preserved training margin floors: actual wrong old answers Nh Nh (two) and Lv Lv (one). No blanket coupling claim. Slab preserves original floor shortfall 0 in B4 and mixed, same owner/initial W/ordered replay visits, actual raw proposal direction chosen 22/27 B4 and 44/59 mixed, slab chosen 4/27 and 14/59, reference chosen once each. Zero scales B4 raw9/24→slab1/27, mixed32/58→7/59; median scale mixed 0→1.0.

Slab mixed correct three B identities (25/27/34), still all heldout form index2. U-10 explicit observed response **I don't know.** with actual learned EOS (not eventless, not forced). One panel: U1/12, not solved refusal. Retention and acquisition benefits need independent verification. 380 passed +11 subtests in detached main research overlay including V632 helper tests, 18 targeted V631 checks. Raw/native full receipt verification [AGGREGATE.json](AGGREGATE.json).
