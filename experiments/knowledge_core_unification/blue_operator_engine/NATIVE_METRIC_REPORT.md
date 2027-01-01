# Balanced physical pullback metric: новая гипотеза после max-sensitivity no-go

## Заранее зафиксировано

Не повторять 5 400 actual CAL ticks. Используем только уже измеренные
6×32 valid ± pairs каждого из двух fixed-W calibration owner seeds
12177/12183; exact original source pins библиотек проверяются до запуска.
Новый held panel — **индексы4–7** отсортированных A-held
комбинаций в каждом из трёх contexts (в оригинальной проверке 0–3),
12 новых prompts/owner, точная непересекаемость. Это post-hoc новая
гипотеза, проверяемая на новых held source combinations того же
exposed calibration owner, **не новая seed-calibration replication**.
Начальное состояние и native W реконструируются побитово до
измерения (original role BPE inventory + original cache preparation,
SHA ровно original owner/projector). Если mismatch — отказ.

## Механизм

Предыдущий max-sensitivity target увеличивал measured response
variance, но не CKA actual native feature geometry. Новая objective —
низкое искажение физической pullback metric G=L S_J Lᵀ на source axes,
с сохранением минимальной чувствительности и нативной физиологией.

1. Balanced isometric lift: из 32 измеренных sensitivity eigen-directions
   выбираем contiguous 24D spectral window с минимальным CV eigenvalues,
   при mean sensitivity >=60% top24 mean и положительном minimum.
   Это не оптимизация по HELD. h/source-code Gram точно сохраняется.
   Same-subspace sham — та же выбранная физическая плоскость и
   singular values единицы, независимая ортогональная ротация
   source assignment внутри неё.
2. Inverse-sensitivity lift: в top24 measured directions компенсируем
   anisotropy gains sqrt(geometric mean eigenvalue / eigenvalue), clipping
   [.5,2] и RMS normalization. **Не изометрия**: source Gram до
   native transport преднамеренно меняется, h остаётся immutable.
   Condition number <=4, full row rank, псевдообратимое отображение
   до фиксированного угла/radial normalization. Нельзя называть
   эту композицию обратимой физикой. Same-singular/source-code
   Gram sham — те же gains и source metric, изменена только ассоциация
   к measured physical eigen-directions. Никакого blanket whitening
   или always-on default.
3. Strong controls: stock, original random isometric, original
   max-sensitive isometric, balanced/isometric sham и inverse/matched
   singular+Gram sham.

CAL-only mathematical prediction (до новых held): top24 physical
eigenvalue CV .3629/.4906 (12177/12183). Balanced windows start4/start8,
CV .3364/.3028, mean sensitivity ~80.8%/~62.7% top24.
Bounded inverse gains .714–1.271 и .554–1.272, condition1.780/2.294;
в measured linearized pullback metric CV ~2e−16/~1.5e−16.
Это точная математика на уже полученном finite-contrast covariance
при выбранном протоколе, **не** доказательство изотропности actual
held physical response после нормировки, спайковой нелинейности и
смешивания с raw native cue.

## Предварительный gate

Primary = actual **delta-feature** CKA. Из actual fixed-W native SLL
feature вычитаем stock feature того же query, чтобы выделить causal
HKB perturbation geometry, а не stock correlation. Дополнительно
измеряем actual delta-input CKA, absolute-feature CKA,
source→transport Gram errors, signed ATP/ADO, event availability
и full-vocab raw score hash. Нет lexical target ID или correct-answer
scoring. Exact CA3/pole/motor/prep и rollback обязательны.

Balanced должен превосходить random, max-sensitive и matched balanced
sham по delta-feature CKA на >=.02, event availability не хуже
каждого контроля, absolute-feature CKA не хуже random-.02.
Inverse также должен превосходить balanced и own same-Gram sham
по этому же критерию. Все thresholds фиксированы **до нового held**.
Даже при pass нужна новая независимая physical calibration/native
qualification; не использовать автоматически.

План 7 режимов ×12 held ×6 actual physical ticks ≈504 ticks/owner,
без новых physical CAL pairs. Source snapshot
native_evidence_source_metric_12177_12183.json.xz точно содержит
исходные calibration зависимости (hashes обоих receipts match)
и новый experimental metric module. 1/1 detached contract test
подтверждает spectral window, matched inverse/sham code Gram,
bounded condition и pre-normalization pseudoinverse. Actual
результаты ниже.

## Реальные результаты (завершено)

1008 новых actual physical ticks (504/owner), 0 duplicated CAL ticks.
Owner/projector reconstructed exactly, rollback exact. 84/84 actual
reads eventful each owner, mean spikes256 in every arm; changed
first physical input and raw full score hash 12/12 for each candidate
vs same-stock query. Exact norm/angle errors ≤4.5e−16; matched held
source Gram error ≤3.9e−16. Physiological count equality is not trace
identity: actual feature/score hashes change and signed ATP/ADO differ
slightly. Native query median signed ATP around −.018, ADO around +.036.

| Physical route | 12177 delta CKA | 12183 delta CKA | 12177 abs CKA | 12183 abs CKA |
|---|---:|---:|---:|---:|
| stock |—|—|.4953|.7377|
| random |.9154|.8744|.5486|.7829|
| max-sensitive |.9437|.8609|.5997|.7673|
| balanced |.9135|.9259|.6001|.7785|
| balanced sham |.9100|.8799|.5501|.7823|
| inverse |.9325|.8084|.5820|.7598|
| inverse sham |.8698|.8147|.5319|.7342|

**Balanced passes predeclared gate on12183 only.** It is +.0461 over
matched same-subspace sham and +.0515 over strong random, but no such
gain on12177 where max-sensitive wins. Inverse fails both: on12177 it
beats own sham (+.0627) but not max-sensitive, on12183 it actually loses
to own sham. Inverse intentionally distorted source geometry (Gram error
.159/.174; sham matched); exact linearized covariance whitening did not
predict held actual physical geometry. Absolute source CKA and causal
delta CKA must not be conflated.

Input delta CKA stays high ~.959–.985, downstream feature delta varies
~.808–.944. No universal sensitivity lift, no production default, no
native learning claims. One-owner conditional success merits a fresh
independent calibration only, not a held-tuned deployment. Receipts
contain actual states/hashes, source/owner pins and exact fit evidence.
