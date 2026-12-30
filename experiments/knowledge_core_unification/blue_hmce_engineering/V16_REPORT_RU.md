# V16 — phase-aware local plasticity: owner-bound admission / exact dose fixture

**Native activation hard-closed.** Раздельный контракт для будущей интеграции V14/V15, не перенос активного Ask writer. V12d portability, независимая phase replication и hidden retention/effect gates ещё необходимы. Никаких изменений native runtime, V1–V15 или Ask ledger. Новый Flat/native owner не создавался.

## Что даёт фактический независимый Ask seed3679

Изучены точные donor `live_equal_credit.py`, `equal_dose.py`, `phase_sham.py`, `REPORT_REPEAT3679.md`, `REPEAT3679_SHA256SUMS` (all9 frozen protocol manifest and all9 final receipt manifest checks PASS). Нативный runtime Wave5 `222ecf8da2bfefef2aa0f13bc231c1d1cec9347c`, source-disjoint fresh seed3679. A96 достиг 24/24. Ordinary B96 calibration дала actual rounded W path ONSET31.3078227341, STOP8.35677619465; prospective 65% per-phase totals ONSET20.3500847772 + STOP5.43190452652. Все B arms по 192 фактических teacher slots, ordinary native teacher/physiology, no held fit.

| Native arm | Actual total W path | A exact+EOS | B exact+EOS |
|---|---:|---:|---:|
| Slack matched |25.781985315784|21/24|0/24|
| Phase+slack matched |25.781985302167|24/24|12/24|
| Sparse angular/norm sham+slack |25.781985316581|21/24|0/24|

Размах actual total 1.44138e-8, strict actual per-phase dose gates pass, а не лишь requested norm/cap. Все 24 B first steps eventful во всех arms: slack/sham все immediate EOS, phase correct navy/plum 6/6 each, cyan/ivory — старые имена Samuel/Vincent. Полный B24 gate не пройден, только один успешный seed (ранний 3677 A_NOT_QUALIFIED неизменён). Дозы по B waves различаются: 15.05988/10.72210/0 slack, 16.02324/9.75875/~1e-8 phase, 15.15788/10.62411/0 sham. Eventful ONSET/STOP 91/69,90/75,94/83. Невозможно считать одинаковыми physiology, temporal path, W displacement или hardware energy. Реальный phase effect со slack и old A protected span в доноре не означает, что одно phase error изменение универсально или что оно сохранит любое старое знание.

Source/report/audit exact SHA pinned `V16_DONOR_RECEIPT.json`. V16 не читает held score/target через geometry и не переиспользует Ask calibration для другого owner.

## Реализация

`phase_plasticity_v16.py` — отдельная fixture-only state machine:

* `SourceSeal`: train/fit/cal raw, exact source revision and full GPT2 occurrence bytes (id/bytes consistency and reconstruction); fixture actual prepared source instance. Отдельная SourceSeal схема — нельзя выдавать внешний target token за source facet или переносить V15/G12 калибровку в V7 без actual native join.
* `FixtureScope`: только реальный `SpikingLanguageLoop` на `_FakeMoE` pinned fixture и явный fixture flag; native Flat scope hard-refuses. Exact source SHA, native `_learn_token` source SHA, runtime SHA, method pins; one owner, one lease `(pid, thread, asyncio task)`, exact source instance and ordered consumed ordinary teacher prefix. Original stock `loop.learn` untouched; active fixture exact `_learn_token` source clone only private `_update_projector` reference replaced. The actual native cloned callsite is authenticated from frame identity, native loop/prediction object, exact `read`/`device_error` and unchanged W. No external arbitrary callback writer, no global hooks. Any failed active fixture invalid/disposable, not a rollback guarantee.
* Phase **not** external model label: derived from actual `out.language_onset` + already consumed ordinary teacher prefix and actual EOS teacher token. ONSET only empty prefix & non-EOS; CONTINUE nonempty prefix & non-EOS; STOP EOS in nonempty prefix. Actual `_PREDICTIONS` receipt and `_credit_stamp`, live unconsumed owner prediction, real ordered event frame ticks; actual tick sequence monotonic across lessons. Teacher error recomputed from actual ordinary score vector and verified byte-exact at native projector writer. No inference mode or output logit modification.
* Actual native eventless teacher is permitted only as ordinary no-write event: no candidate writer call, exact W before/after, update count0, actual dose0; deficit remains in ledger, no forged event or budget fill. Per-phase budget from complete stock scope: exact immutable source/lesson/position/phase ordinary teacher digest, before/after W lineage, clock, update counts, actual FP32 rounded W path and independently rehashed native receipt. Public arbitrary `Record` cannot create qualified reference. No held/unknown/changed revision or incorrect prefix can consume a slot. Three phases separate; no CONTINUE silently folded into ONSET.
* Candidate error only at final rank-one native projector writer, after original upstream local credit produced; true ONSET error = .5 native error + .5 matched target-vs-EOS error axis, renorm to actual error norm. STOP/CONTINUE exact original. Sham DAG-free sparse SHA-selected four independent distractor columns outside teacher/EOS, projected into nullspace of native error and all-ones vector; exact matched local angle/norm and non-target tangent. No target IDs in source geometry/route; the ordinary supervised teacher at actual update legitimately has target column, but inference gets neither target nor phase instruction. No output authority.
* Matched dose fixture shrinks write-read only as necessary to enforce remaining prospective `.65 × native reference` per-phase budget; original learning gain unchanged. Preflight exact tiled FP32 expected rounded W bytes/norm, call exact actual pinned `_update_projector`, post W SHA/actual applied norm exact, native last_token_error unchanged. Ledger settles *actual* not requested norm and tracks each actual phase/tick/event, underfill and update counts. The fixture tolerance 2e-6 is deliberately for this small component, not a new preregistration or relaxed version of donor actual 192-slot gate.

Critical distinction: V16 does **not** port donor protected A span/slack reserve or assert phase-only has the same learning effect as phase+slack. It qualifies the admission/callsite, local teacher error contrast, norm sham and actual per-phase dose mechanics. A future old-A margin reserve is independent train-only state and must use separately qualified exact owner/native history, no held calibration, with native rounded margin and free old response gate. V12 source residual, V15 geometry, and V16 phase projector cannot be stacked without a new composite control and same owner/read-W receipts; no duplicate transformation, no implicit phase assignment to literal clauses.

## Component receipts

7/7 tests PASS. Actual SLL original stock passive fixture equals direct native `learn` result and entire export state, exact native `_learn_token` untouched. Candidate actual W hash matches tiled prediction; matched phase/dose/sham, exact standard STOP, separate CONTINUE, no-event exact zero write and missing ONSET budget explicitly refuses completion. Foreign thread/stale scope, mismatched source revision/held/altered raw, false onset/prefix/EOS, arbitrary direct writer call, arbitrary reference record and tampered stock receipt all refuse. Actual fixture state not equivalent to entire organism; these are method-level tests.

Full 50,257-column actual SLL **synthetic cortical fixture**: four arms, same pristine W516×50257, 8 actual fixture teacher positions/24 fixture event frame ticks, all 8 eventful, original physical owner not instantiated. Two teacher positions per arm; stock ONSET .20618586242, STOP .20618611574. Equal capped active fixture results:

| Fixture arm | ONSET actual W path | STOP actual W path |
|---|---:|---:|
| Dose |.1340196877718|.1340199261904|
| Phase |.1340203881264|.1340199112892|
| Sham |.1340196877718|.1340199261904|

Per-phase spread 7.00354576e-7 / 1.49011612e-8. All fixture dose endpoints within 2e-6; matched true/sham local cosine .923881398864/.923881397929, norm .999989388923/.999989403870, angle~.392694 rad (error-space angle, not sensory 64D V15 transport angle). Same initial actual native full vocab score/read hashes; actual rounded W certificates exact. Different true/sham W direction, not better answers. CPU one thread, full fixture wall 11.08s, peak RSS609524KiB. No native free-generation efficacy, full-owner physiology, training transfer or GPU claim.

## Compatibility with V15, subsequent actual qualification

1. V12b/c raw strict parity FAIL preserved, specifically owner-local cached tensor object identity/version; V12d exact portable-cache semantic contract must first independently qualify with raw distinction visible. Do not waive strict mismatch. P11 stock-only parity is useful but not active teacher qualification.
2. Repeat independent true phase+slack vs same-dose slack and angular sham using fixed source-disjoint unseen seed and native actual hidden retention; no seed selection; include same per-phase actual W path and temporal path distribution/eventful/physical tick counts, independent full-vocab native EOS/paired source correctness. Partial B12 evidence does not meet full joint A/B gate. Keep negative earlier 3677, no default flag.
3. Native V15 if independently qualified acts before CA3 preparation/actual physical read; V16 proposed writer scope acts only once during subsequent ordinary teacher, not in evaluation or source geometry. Require actual source/facet/revision preflight G12/G7/V11 complete actual occurrence/selected cue/physical receipt, exact native owner, source-resolved physical teacher onset/prefix/clock and actual score/error/read, matching same W writer, full rollback. V15 source route distinct from phase; literal query-only clause does not become STOP, unknown source not eligible, unqualified V15 geometry remains stock.
4. First compare bare/native passive original stock (V12c-style actual receipt, no extra forward). Then single-seam active controlled phase candidate; only after independent qualification old train-only reserve + matched sham actual dose, eventually V15 geometry×V16 writer **factorial** interaction (stock, geometry only, writer only, combined and appropriate matched controls) with hidden transfer/A→B/B→A, eventful full vocabulary, independent learned EOS and exact old answers. Unknown/held must not open training lease. No output masking, inference target token, cross-owner credit or inferred physical phase. Keep runtime active gates closed until all applicable gates pass.

## Reproduction

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=..:../blue_hmce_native:../blue_hmce_relation_gate:../../..:../blue_hmce_research ../../../../.venv-lane1-cpu/bin/python -m unittest -v test_phase_plasticity_v16
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=..:../blue_hmce_native:../blue_hmce_relation_gate:../../..:../blue_hmce_research ../../../../.venv-lane1-cpu/bin/python experiment_v16.py
```

Exact sources `V16_SOURCE_PINS.json`, donor receipt `V16_DONOR_RECEIPT.json`; full fixture native writer receipts `results_v16/full_fixture.json`, component logs. `V16_SHA256SUMS` verifies frozen package. No push/merge from this component.
