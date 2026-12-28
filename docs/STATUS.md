# Живой статус и журнал измерений Flat / Lane1

Активен нативный Flat. Исторические результаты отдельной лаборатории перенесены в [архив](archive/connectome/README.md), включая исходные журналы от 21–25 декабря. Они не доказывают качество Flat.

## 1. Состояние репозитория и чистка

* В корне и `docs/` оставлено **ровно 5 канонических `.md`-документов**: `README.md`, `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/PROTOCOLS.md`, `docs/STATUS.md`.
* Архив: `141` старый файл (одноразовые корневые скрипты, `.ipynb`, `.diff`, `.patch`, `.zip`, устаревшие `.md`) перенесён в `archive/legacy_root/` и `docs/archive/legacy_md/`; `3 485` старых `.log`-файлов (`99.15 МБ`) удалено; оставлено `11` корневых `.py`, реально импортируемых тестами/инструментами. Полный журнал: [CLEANUP_MANIFEST_2026-12-21.csv](archive/CLEANUP_MANIFEST_2026-12-21.csv).
* `data/` и `Produce/` (junction на `D:\Ziwago18-storage\`), `C:\Users\yarma\Desktop\Ziwago18original` и `reports\speech\.venvs\` **не трогались**.

---

## 2. Починки существующего живого контура (путь 2)

| Проблема | Правка | Эффект |
|---|---|---|
| Выделение `3.65–4.94 ГБ` дендритных банков в SLL-режиме | [flat.py](../ziwago/organism/flat.py#L3339): убрано безусловное `readout._ensure_token_col(...)` при `learn_spiking and not learn_dendritic` | Нет лишнего роста `w_dend_out*` при работе только через `SpikingLanguageLoop` |
| Тормоз `torch.quantile` в гомеостазе | [neuron.py](../ziwago/core/neuron.py#L513-L526): замена на интерполяцию через `kthvalue` | Микробенчмарк: `0.569 с → 0.197 с` (**2.88×**), `max_diff = 2.38e-7` |
| Доминирование частого токена `,` в `W` | [spiking_language.py](../ziwago/cortex/spiking_language.py): добавлен опциональный `projector_optimizer="rmsprop"` + `projector_weight_decay` | Тест `test_sll_rmsprop_prevents_norm_blowup` прошёл (`max/min < 2.5`) |
| Ошибка отката `_tick_mutating` в `IntegratedOrganism` | [integrated.py](../ziwago/organism/integrated.py#L933-L934): безусловное удаление `_tick_mutating` в `finally` | Починены оба падавших теста в `test_v20_integration.py` (**61/61** в v19+v20) |

---

## 3. Внешнее обучение Flat — локальные проверки (2026-12-25)

Изолированный альтернативный SLL readout (mean-CE) добавлен как кандидат
внешнего обучения, не как новый runtime-слот. Синтетический CPU-замер
512×516, 32 класса, 4 эпохи, minibatch=32: 2048 позиций, 0.02193 с против
0.34761 с последовательного fit (~15.85×); при разных LR (6.4 против 0.2)
оба метода дали 256/256 на синтетическом holdout, NLL 0.231336 против
0.231275. Это не сравнение полных тренеров и не доказательство паритета;
оба правила явно различаются, перенос в живой организм не проверен.

Проверка CI при переносе: исходный сбор тестов падал на семи модулях после
чистки 21.12, поскольку восемь вспомогательных Python-скриптов, импортируемых
тестами, были исключены из дерева. Они восстановлены **без переписывания** из
публичной истории `b5921fd`; коллекция на CPU теперь проходит (3598 тестов).
Недоступный исторический V7 runner не реконструирован: только три теста,
которые непосредственно его вызывают, явно пропускаются при отсутствии файла;
остальные проверки query preparation продолжают выполняться. Затронутые
модули: 41 passed, 3 skipped. Полный долгий набор не запускался.

### Wave 5: внешний Flat trainer (без изменения текущего GPU-прогона)

Добавлен публичный API `fit_full_flat`, две реализации полного CE,
точный лимит попыток и раздельный счётчик позиций, на которых присутствовало
событие. Для проверки вклада рекуррентных весов добавлены четыре
транзакционных плеча: no-op, SLL, Cortex+Mesh, полный кандидат. Они не
заменяют независимое живое оценивание, не выпускают слот в организм
и не дают права заявить успешное усвоение.

Изолированное ускорение нативной таблицы VSA:
CPU PyTorch 2.6.0+cpu, два потока, 1024 синтетических **неразрешённых**
BPE ID, исходный размер SDR 2048 (8×5 активных адресов), выход 64,
три повтора: медиана 2.43137 с последовательным методом против
0.13363 с компиляцией, **18.20×**, все элементы побайтово равны.
Нативная таблица базовых кодов и проекция не записываются при компиляции.
Это измерение специального fallback-случая, **не** ускорение полного
GPT-2 словаря, обучения или физики организма. GPU и фактический корпус
для этой новой оптимизации ещё не проверены.

### Wave 6: рекуррентная композиция и контекст — CPU evidence

На синтетических нативных компонентах (16 зон × 128 нейронов, 64
группы; B=16, T=64, PyTorch 2.6.0 CPU FP32, 2 потока) замерено
внешнее рекуррентное forward+backward, три чередующихся повтора:
factorized 0.30888/0.34890/0.25499 с; composed
0.16198/0.16215/0.26319 с. Медиана 1.905×, максимальная абсолютная
разница активности 7.45e-8, градиентов групп 2.61e-8.
Это сравнение **только** редуцированной коры при фиксированной
групповой геометрии, не обучения на языковом корпусе, не полного
организма 16×1024, не GPU. Реализация сохраняет factorized по умолчанию.
Контроль document-context, exact cap, recomputation и balanced-zone loss
в `tests/test_flat_research_acceleration.py`. Пока нет новых показателей
полезной нативной генерации, притирки или сохранения старого знания.

### Wave 8: TRACE-FIRST 2.0 implementation, CPU validation

This research branch adds a structured corpus/role annotation compiler,
train-only active curriculum, exact post-role feature assembly, mixed
raw/temperature full-vocabulary CE, normalized tangent projector update,
F0 frozen captured trace replay, F1 native-coordinate grouped training,
strict CCL masked weighted lift, private full-runtime anchor preflight and
matched transactional acceptance gates. Existing native physiology and
learning rules remain unchanged. No production state, candidate or corpus
is included. No GPU or new mass training has been executed.

CPU synthetic dual-temperature CE microbenchmark (PyTorch 2.6.0+cpu,
2 CPU threads; 128 scored positions, 516 features, 8192 vocabulary,
2048-column chunks; five alternating repetitions): separate passes
0.10748/0.11612/0.17210/0.10427/0.10538 s vs shared-logit pass
0.11004/0.07091/0.08425/0.06745/0.04982 s. Median 1.516× isolated
forward/backward, absolute loss difference 0, max feature-grad difference
7.45e-9, weight-grad difference 1.03e-8. Not an end-to-end speedup or a GPU
measurement. The grouped dynamics and role trace input path remain
approximate; F1 before/after scores cannot establish natively useful speech.

CCL's synthetic 256×256 case (32×32 grouped, 13,044 mutable edges,
4 old directions) converged in 13 iterations; max coarse residual
3.38e-10, protected response 5.51e-19, zero immutable/bound violation.
It is not a full native retention experiment. F0 replay tests use explicitly
synthetic supplied trace observations. Tiny Flat anchor/acceptance tests
exercise real transaction/clock/restore mechanics but not real speech.
Remaining before mass training: genuine production checkpoint under this
source, verified corpus/tokenizer/license provenance, native capture/export
of pre/post-role features and physical evidence using the new observation
context on an actual recipient, protected input sketches,
all-zone native trajectory calibration, matched free generation and released
plasticity retention trial. Do not infer x=0 or transfer success from tests.

Local combined CPU contract run: **118 passed** in 38.38 s (Python 3.12,
PyTorch 2.6.0+cpu, 2 Torch threads; one upstream pytest plugin deprecation
warning). Includes all new TraceFirst suites, tiny actual Flat anchor and
F1 entry-point contract with a 32-token fixture, previous full-Flat trainer,
grouped cortical, reduced Mesh, full-vocabulary objective and handoff tests.
This is not the complete historical suite and does not measure learned native
language on the real 16×1024 receiver.

Final follow-up: F0 and F1 use the same single-pass mixed CE with constant
foil margin. Observational capture helper exercises the real native
`cortical_features` on synthetic physical-frame fixtures (not a full living
organism), including failure and method restoration. The combined local CPU
suite on the final source, including capture and old regressions:
**130 passed**, 34.89 s, same upstream deprecation warning. The synthetic
dual-CE benchmark can be repeated via `tools/benchmark_trace_dual_ce.py`
without any model, corpus, GPU or private data.

### Wave 13 — exact capture and organism integrity (2026-12-25)

Implemented a bounded native F0 capture/split entry point, optional alternative-aware
raw EOS rank objective (training-only), raw native token diagnostics, CA3 identity
preservation through sort/compaction, corrected same-cue SWR trust region, matched
warmup schedules and absolute retention/rolling exposure gates. CPU tile host
read batching measured 1.82× on a 1024-neuron microbenchmark with exact state
parity tested. 378 CPU contracts passed, 1 CUDA skipped; two reproduced
pre-existing legacy assertions explicitly deselected.
[Research details and limits](archive/WAVE13_CORE_RESEARCH_2026-12-25.md).
Wave10 failed native generation; no production assimilation or GPU test in Wave13.

### Wave 14 — profiled external learning (2026-12-25)

Research implementation: independent F1 recurrent dynamics-only fit (native decoder frozen), opt-in alternative-aware EOS objective in F1, native physical exposure capture and strict train-only calibration reduction, raw native free-generation probe, captured pair representation-margin ceiling, actual per-owner training inventory and opt-in causal padding-tail trimming. See [Wave 14 methodology and module roadmap](archive/WAVE14_PROFILED_TRAINING_2026-12-25.md). No mass GPU training, new native G3 generation result, live assimilation, 30B capability or full-GPU speed claim. Candidate readiness remains blocked on genuine native content, full-vs-decoder gain, all-zone corridors and continued-learning retention.

### Wave 15 — native matched F0 and education (2026-12-25)

Research implementation on Wave14: byte-bounded exact rank caching and dense tangent update, bounded batched physical evidence capture with optional strict destination support, independent matched F0 EOS-off/on native rollout pilot, detached native CA3 retention/acquisition/no-match audit. Separate source-attributed education corpus: 5,658 actual pages, 94 book families, 11 subjects represented in train/dev/reserve, 8,635,677 document-local scored positions and 7,601 derived human-text continuation tasks. Source metadata CC BY4 plus sampled primary source verification, not clearance of every page. Corpus and receipts private Library artifacts; not in Git. [Methodology](archive/WAVE15_GENERATION_AND_EDUCATION_2026-12-25.md). No mass GPU training, new full-size G3 useful generation, assimilation or capability equivalence claim.

### Offline RF-NL joint-margin probe — isolated research candidate (2026-12-26)

NumPy CPU mathematical tests: 7/7 passed, including explicit Jacobian parity,
nonuniform joint conflicts, and 20 random synthetic feasible final updates
with no false infeasibility witness. Synthetic 256 constraints × 516 features
× 50,257 columns: 111 selected columns; one 64-iteration-per-start search
with one OpenBLAS thread took 1.1896 s, positive numerical gap 0.217616.
The compact FP64 aggregate is 458,208 bytes versus 53,109,989,376 bytes for a
hypothetical dense FP64 Jacobian; these are array-size estimates, **not** peak
memory or a measured speedup over a dense implementation. Native tiny capture
bridge is included in CI; not yet run locally (PyTorch unavailable in this
environment). No G3 capture, training, actual language or retention result.
This tool is external to the runtime-source hash and does not modify weights.

### Offline RF-NL minimal intervention — paired research candidate (2026-12-26)

NumPy CPU tests: 7/7 new, 7/7 preceding witness tests. A two-column analytic
unit-sphere example (FP32 source; target margin 0.4) has exact unit-sphere
minimum 0.2842822744; numerical relaxation lower 0.2828426948, independently
verified proposal radius 0.2842837751. Twenty of twenty synthetic small
known-feasible instances returned verified proposals, with no numerical
infeasibility label on those instances. One synthetic 516 × 50,257 FP32
projector, 256 margins, 109 selected columns: known feasible comparison
radius 0.2364370383; verified proposal radius 0.0123452745, numerical lower
0.0122604260, 28 proposals, elapsed search 0.0818 s (one OpenBLAS thread,
64 inner sweeps, inputs already prepared). This is one CPU synthetic search,
not full native inference, measured GPU speed, or evidence of useful speech.
The native bridge regression is in CI; local PyTorch unavailable. Runtime
source, checkpoint and actual organism are unchanged.

### Offline RF-NL active registered-vocabulary solver — isolated candidate (2026-12-26)

NumPy CPU tests: 8/8 new, 7/7 preceding witness, 7/7 minimal intervention;
20/20 small synthetic known-feasible full-vocabulary cases returned verified
patches, zero false numerical infeasibility labels. Seed-59 synthetic FP32
516 × 50,257 projector, 64 target positions, two generated stronger foils per
row: 0/64 passed after first subset, 64/64 after adding 64 further pairs
(128 total); final independent full vocabulary scan passed. Two full scans,
two cached intermediate checks; total prepared-input search 0.6562 s, final
verified radius 0.4035006876, numerical lower 0.2355136245 (substantial remaining
gap; not minimum). Frontier 321 entries/row, 328,704 bytes for score/index
arrays; build 0.3278 s. Three paired repeated checks: cached median 0.000715 s,
full scan median 0.136198 s, isolated lookup 190.5×; strongest competitor IDs
matched and scores agreed at absolute tolerance 2e-15. First run 203.1×.
These are isolated CPU lookup measurements, not end-to-end native/GPU speedup;
short searches may not amortize the build and independent final audit.
Runnable synthetic benchmark added. Native tiny bridge test pending CI;
no local PyTorch/GPU, G3, native language or retention result.

### Wave 21 — reversible native capture preflight (2026-12-26)

The BPE answer and complete alternative preparation now runs inside the existing read-only evaluation transaction; exact original source digest is checked after preparation. The cache remains part of protected runtime state. CPU regressions cover previously unseen BPE pieces, strict destination support, invalid alternatives, repeated capture on one instance, observer cleanup and exceptional budget rollback. The original patched Wave15 source passed the separate strict-deterministic G3 integrity preflight (Wave23, all seven arms); the merged main source has a distinct runtime-source identity and requires its own pinned G3 verification. On the local Wave14/15 + Wave21 integration, 84 targeted CPU tests passed (including the archived-lab boundary and native capture/replay contracts). No new GPU experiment, checkpoint mutation or language-learning result is claimed by this integration.


### 2026-12-26 — интеграция Wave14–15, rollback и аудит
- Сохранена архивная граница Connectome. Активные запускаемые обучающие workflows систематизированы в [training/](../training/README.md): 51 вход, 10 направлений workflow + Cortex API. Старые импорты и CLI сохранены. Реализации, участвующие в хеше runtime-source, остаются в ziwago; фасады не дублируют их.
- Три узких исправления: evaluation_context отклоняет незавершённый одноразовый prediction credit до snapshot; native greedy/teacher используют согласованный tie-break по исходному порядку столбцов при неизменных logits; handoff не принимает потерю ранее ненулевого столбца projector. В CPU/рантайме новое значение source SHA требует самостоятельного preflight. Проверка кандидатного CPU-патча: 8/8 выделенных регрессий, 198 прошедших в расширенной выборке; 7 failures и 9 ошибок setup воспроизведены и на чистом Wave15 (legacy fixture/data). Это не полный green suite и не G3-результат.
- Проверка Wave21 точного native capture идёт в CI; исходная Wave25 GPU-диагностика использует собственную неизменённую версию. Никаких новых весов, ни нового обучения, ни научного утверждения о восстановленной речи.

### Representation-first diagnostic — isolated candidate (2026-12-26)

The native pair-ceiling diagnostic prepares response/alternative token IDs inside
`evaluation_context` and verifies the exact anchor in a finally guard, including
on exceptions. This closes a separate BPE memoization mutation path after the
Wave21 capture fix. The pair-ceiling calculation gathers selected projector
columns before converting to FP64, preserving the original finite-value checks
and bound. For 516 × 50,257 FP32 weights this removes the full 207,460,896-byte
FP64 conversion allocation (not a measured peak VRAM reduction). A local NumPy
synthetic arithmetic comparison at 256 pairs was exactly equal; Python syntax
checks passed. Actual PyTorch/native fixture checks are added to the existing
CPU CI suite; no local PyTorch/GPU or production G3 result is claimed. This
package-source change requires a new pinned runtime-source preflight before
native use; no existing pilot or checkpoint is changed.

### RF-NL research integration — 2026-12-26

Integrated the isolated pair diagnostic (#3) and the dependent joint-margin,
minimal-intervention and active-vocabulary research stack (#4 → #5 → #6).
All four original heads passed their GitHub Tests and Python syntax workflows.
The independent integration review confirmed that the research tools do not
write native weights or grant release. The active-vocabulary verifier uses a
conservative FP64 cancellation allowance based on feature and projector
magnitudes, including a regression for identical columns at extreme finite
feature scale. This is a numerical safeguard, not an interval certificate.
The diagnostic patch SHA covers value bytes; the separate native receipt
records the anchor and token/column map. No claim of authenticated slot
binding or exact native CUDA logits. The replay feature reconstruction itself
uses a finite comparison tolerance; exact native scores/rollout remain
separate experimental gates.

The #4–6 tools are outside the runtime-source hash. The #3 package change
makes the runtime-source SHA distinct from the original G3 pilot; exact
anchor/preflight must use the newly pinned source identity before any G3
experiment. No GPU job, training, native attachment, or weight installation
was performed for this integration.

Current integrated runtime-source SHA:
700943004796c774eb501a2a50bd927c17b58405e188308387dfe2f848958b10.
The minimal/active solvers intentionally freeze native zero columns. This is
stricter than the live handoff contract (which permits zero-to-unit activation);
an infeasibility result from those solvers does not rule out that wider policy.

Final combined local CI contract: 308/308 tests passed on PyTorch 2.16 CPU;
3919 tests collected, compileall and git diff --check passed. This is the
selected CPU gate, not a full GPU/G3 validation or passage of all 3919 tests.

### Wave29 — cumulative organism integrity / exact performance consolidation (2026-12-26)

Rechecked the accumulated Wave11–28 findings against main and integrated
verified implementation fixes, keeping the previous Wave11–25/PR #3–6 work
intact. See [cumulative audit ledger](archive/WAVE29_CUMULATIVE_AUDIT.md)
for each finding, disposition and deferral. Core fixes cover byte-exact
signed-zero/NaN rollback, pending prediction ownership across failed public
restores, deterministic PPR/real graph paths, atomic DHT validation and
unambiguous memory-repair ownership, theta gate/cue handling, saturating
int16 lifetime counters, nonfinite replay rejection, deterministic TDR and
pre-Mesh ranking, unique versioned corpus identities and explicit capture
protocol provenance. Unchanged verified slots avoid redundant writes;
strided hashing and Pool A ranking preserve their original byte/order
contracts. Packed-frame observation remains opt-in, not adopted by default.
Strict opt-in retention baseline and native physical exposure criteria do
not rewrite previous plans. No change to master checkpoint or original G3
weights, seed, topology, or native learning rules. No GPU run.

Final combined CI-selected CPU contract: **569/569 passed** in 163.44s on
PyTorch 2.16.0+cpu, 4052 tests collected; compileall and git diff --check pass.
The run included 46 test paths (including all new regressions) on the final
integrated Python source, with no source edits during execution. This is not
passage of the full 4052-test suite. Earlier unrelated baseline-only fixture
failures are documented in the audit ledger. New runtime-source SHA:
`f00e9cfeb2ce0aa4b732943cac1ac1ed4e95d70cda6ad60aa458f93e974dc1bb`.
The original exact G3 runtime-state SHA is a separate identity. New strict
A–G preflight is required before any new native G3 GPU experiment. No claim
of useful language generation or live assimilation is made.

### Wave30 — physical lifecycle, chemistry, numerical diagnostics (2026-12-26)

[Independent audit and dispositions](archive/WAVE30_PHYSICAL_AUDIT.md).
Verified chemistry finite/atomic field and cadence fixes; exact global NO
normalization reuse; protected synapse decay, transfer bookkeeping, valid
clock/weight/gate constraints, rare subnormal target stability and COLD
conductance fallback; local callback-free atomic first-tick rollback; true
physical NREM sampling and onset metadata; one canonical criticality monitor
with synchronized configuration/readiness. CPU-only exact inactive recurrent
resource fast path and lazy multirate defaults are adopted; CUDA ejection
reference path is unchanged. Normal FP32 source comparisons and independent
promotion-accounting review documented. No GPU or actual G3 claim.

New standalone offline probes: [physiology equilibrium / NO tail](archive/WAVE30_PHYSIOLOGY_EQUILIBRIUM.md),
[ensemble MR calibration / delayed feedback](archive/WAVE30_CRITICALITY_AND_CONTROL_DIAGNOSTICS.md),
[isolated kernel performance](archive/WAVE30_PHYSICAL_KERNEL_PERFORMANCE.md).
The load gap, normalized NO amplitude persistence and apparent criticality
under nonstationary input are reproducible diagnostic findings, not permission
to alter the live setpoints or bypass learning/sleep. Actual observed native
load, gate reasons, exposure, weight change and free generation needed.

Final combined local CI-selected contract **888/888 passed** in 161.48s
(PyTorch 2.16.0+cpu; 62 paths), all 4227 tests collected, compileall and
`git diff --check` pass. This is not execution of every collected test.
Runtime-source SHA `e0bf3ca2e6059241837d5dc5a8cdac7fe111604a6258237b88828276217bf300`.
Original G3 checkpoint, seed, runtime-state identity and weights remain
untouched; this new source requires independent strict A–G preflight before
any new exact G3 native experiment.

### Wave31 — modular integrity, response geometry and exact performance (2026-12-26)

[Full modular audit](archive/WAVE31_MODULAR_AUDIT.md). Five independent
module reviews and integrated regression checks fix shared Cortex geometry
ownership, cross-example connector credit, invalid Mesh/PLV evidence,
memory trace/replay identities and no-learning callback writes, action and
control input admission, transactional credit context ownership, and exact
handoff protection. Ordinary valid fixture paths compared independently.
Offline response portfolio and VSA feature-equivalence ceilings add new
diagnostics without activating new slots or changing the native seed, codebook
or anatomy. Full official GPT-2 reference BPE scan (50,257 tokens) found no
exact raw SDR or pooled initializer collision; forced fallback aliases are
conditional, not evidence about the exact G3 checkpoint.

CPU-only isolated exact accelerations: REM recombination 3.63×, CA3
recall 1.32×, closed-gate language verification 10.91×, complete frozen
trace preparation 1.16×. These are not end-to-end or GPU speeds.

Final combined local CI-selected contract **1147/1147 passed** in 242.68s
(PyTorch 2.16.0+cpu; 74 paths); all 4353 tests collected, compileall and
`git diff --check` passed. This is not execution of all collected tests.
Runtime-source SHA:
`e07aa89152033ceabfefeb11633efd7f21fa13c3717eefebad04637029c07dd1`.
No GPU run, master G3 checkpoint, living seed state or learned weight
modification. Independent strict A–G preflight is required for this source
before new native G3 GPU research. No restored language or assimilation claim.

### Wave32 — consolidated upstream engineering integration (2026-12-26)

[Independent engineering audit and comparisons](archive/WAVE32_ENGINEERING_INTEGRATION.md).
Merged PR #7–16 with the pinned integrated branch fc2d3a4 and optional
H2S branch 4900963, preserving Wave31 conflicts and previously verified
guards. Repaired numerical underflow/cancellation cases, restored atomic
volume candidate validation with packed predicates, protected default
configuration identity, retained old native quantile sampling with fused
thresholds and exact logical gather. Independent baseline/candidate
tiny-organism SHA matched initialization and each of five physical ticks.
Offline representation, snapshot/RNG, causal eligibility, dual-path,
stratified sampling, structural-mask and single-contact tools incorporated
without granting live skipping/pruning/stream migration. H2S remains OFF
by default and for the original G3 protocol. Reproduced 96/96 restored
counterfactual control observations in the synthetic two-tick native fixture.

Final merged selected contract: **1369 passed, 3 CUDA-dependent skipped**
in 259.53s (92 test paths, PyTorch 2.16.0+cpu); 4578 tests collected,
compileall and git diff --check pass. These are selected CPU tests, not
execution of all 4578 collected or a G3/GPU certification.

Runtime-source SHA:
`ae9bb3c4f834c3ceec635aae5465ebc96e94cb05f13977e9caca127eaeaf0a31`.
Original G3 checkpoint, physical identity, seed and learned weights
unchanged. New exact G3 A–G preflight still required before further
native experiments. No language-generation recovery or live assimilation
claimed.

### Wave33 — six-direction native integrity and research swarm (2026-12-27 EET)

[Consolidated audit, evidence and research directions](archive/WAVE33_SWARM_AUDIT.md).
Native fixes across chemistry/physiology, Cortex/Mesh, integrated credit and
physical receipts, memory/plasticity, control/homeostasis, language evaluation
and diagnostics, and synapse/multirate kernels. Preserve ordinary state
history, reject invalid evidence before guarded writes, and avoid
speculative changes to the biological model; the explicit locally
disabled dormant-plasticity gate now follows active-zone semantics.
Fixed evaluation class-cache poisoning, native feature geometry and
centered EOS accounting; added offline signed-convex-hull family margin
bound. No production token bans, new learning rules, forced routing,
memory code migration or enabled H2S path.

Exact same-seed whole small native CPU state comparison against Wave32 base:
seven out of seven matched receipts (initial, plan, post-plan, four
reward/presentation/credit sequences), including after all patches merged.
Final selected local CI contract **1560 passed, 3 CUDA-dependent skipped,
15 subtests passed** in 292.36s (114 entries, PyTorch 2.16.0+cpu).
4746 tests collected, compileall and git diff --check pass. These are selected
CPU tests, not execution of all collected tests or exact G3 validation.
Independent baseline-only legacy fixture failures are documented in the
respective audit archives.

Isolated verified CPU improvements: volume 2.49–2.59×; DHT contextual replay
2.51× and equal-budget verifier 4.76×; passive working memory 2.08×;
sparse strided quantile 3.38–6.35× and large resource-spend 1.18×
(4 MiB temporary avoided). No end-to-end or GPU speedup claim.

Runtime-source SHA:
`772b244741722963c317d420400b0bc90df0e2d4645007bb42e0784471d3cce3`.
Original G3 checkpoint, receiver state, learned weights and pinned Wave27
pilot left unchanged. This source requires new exact G3 A–G preflight and
native functional/retention evidence before any next transfer experiment.

### Wave34 — physical integrity, wiring and external training (2026-12-27 EET)

[Consolidated audit and primary research](archive/WAVE34_SWARM_AUDIT.md).
Fixed native generation rollback omissions, staged action/chemical reward
admission and rejected delayed replay credit referencing newer physical
buffers. Further verified corrections to delayed routing, Mesh tick identity,
chemical saturation and clocks, dendritic/neuronal/synaptic admission,
DHT allocator and native CA3 writes, and external SLL centered loss/gradient.
Added read-only wiring delivery and nuisance-invariant role margin diagnostics.
No speculative native chemistry, anatomy, or learning rules activated.

Final selected local CI contract: **1885 passed, 3 skipped, 15 subtests passed**
in 223.18s (139 entries; PyTorch 2.16.0+cpu), 4888 tests collected. **12/12** same-seed whole
small-native state/plan/settlement SHA receipts exactly match Wave33;
independent actual late generation failure now restores SHA. Isolated
performance: 64 MiB → 1 MiB random topology key buffer, chemistry
reference 2.63–2.90×, repeated DHT retrieval 2.99×, global criticality
push up to 1.70× process CPU. No whole-organism/GPU speedup claim.
Runtime-source SHA `672845fce03b8cb7143fef2fa23242e6de1fde6769d5bdcc583cea9b2e9fe339`.
Wave27 continues on its pinned old source and state. New-source G3 A–G
preflight and native language/retention evidence remain required.

### Wave35 — exposure-time credit and scientific integrity (2026-12-27 EET)

[Consolidated audit and primary literature](archive/WAVE35_SWARM_AUDIT.md).
Historical apical/dendritic and SST updates now consume exact immutable
physical exposure evidence instead of later caches. New protected ring
receipt metadata is intentional. Full strict same-state restore exact;
ordinary former fields/receipts exact 12/12 after excluding only new tuple
index 8 (comparison projection, not acceptance). New source SHA:
`f961d6f2a906ad7fe5ac658acfe631abe103222cb08e52f6f2b4b9d8b63c79b0`.
Additional verified native physiology, synaptic events, spatial admission,
memory phase/recall identity and external loss/gradient fixes. Offline
metabolic delivery, boundary NO, replay provenance and ResponseTwin
calibration probes are diagnostics, not new live policies.

Final selected local CI **2097 passed, 3 skipped, 15 subtests passed** in
203.71s (169 entries; PyTorch 2.16.0+cpu), collection 5056. First expanded
pass also reproduced six pre-existing failures independently on Wave34;
retained 20 passing cases from those two added test files via explicit
node selection, with all six baseline failures documented in audit. No
new failure or claim of all 5056 tests executed.

Isolated CPU performance: same-age simultaneous wake update_tiers 2.36×,
physiology advance 1.87× with FP64 inputs, REM 1.46×; combined sleep
safety preflight 0.87× retained as honest tradeoff, no whole/GPU speedup.
Actual 16-tick tiny CPU metabolic ledger endpoint residual 2.22e−16;
model gross ATP use/fresh delivery different by ~2.5× between two zones,
not causality or joules. Old pilot Wave27 untouched, new G3 validation
required before testing this new runtime source.

### Wave36 — provenance, precision, memory and restore integrity (2026-12-27 EET)

[Consolidated audit, benchmarks and primary research](archive/WAVE36_SWARM_AUDIT.md).
Native source SHA `dea00c4fc1d8ffa509ed4cf629e6c125bf4c9aa90b6f26571e84fcab7d162ec8`.
Exact 12/12 whole raw native same-seed state/receipt hashes versus Wave35;
default receipt v1 retained. Restore structural admission and fail-stop
interlocks, FP32 native synaptic credit under ambient AMP, exposure
provenance, chemical source precision and bounded invalid-input admission,
memory and mixed-age wake/residency fixes. Offline legal sequence
marginal objective, response secants, checkpoint planning, chemical
boundaries and chronological replay; no new native policy selected.
Optional bool receipt payload 37.39% smaller; mixed-age CPU wake
1.31–2.53×, quiet/emitting volume 1.14–1.34×, DG2048 3.70×.
Explicit restore ~1.76× slower; guarded CA3 recall 0.76×;
none of these are full-organism/GPU performance claims.

Final selected CPU gate with SciPy import blocked:
**2264 passed, 3 skipped, 15 subtests passed**, 253.06s
(180 entries, PyTorch 2.16.0+cpu); 5223 tests collected.
Wave35 hosted CI missing-SciPy reference now replaced with NumPy quadrature.
One nested evaluation regression detected at integration, fixed and retested
before final gate. No G3 or GPU execution in Wave36; prior Wave27 pilot
unchanged. Exact new-source G3 preflight still required.

### Wave37 — physical clock, provenance and external probability (2026-12-27 EET)

[Consolidated audit, evidence and primary research](archive/WAVE37_SWARM_AUDIT.md).
Native source SHA `8403a086bc6aa2ffa57131683ff1ae6b5a03268959b879bb03d59e3c829af2d8`.
Exact 12/12 whole raw native state/receipt hashes versus Wave36, no projection.
Two actual full-runtime rollback faults fixed: version-bypassing NumPy
checkpoint writes and omitted telemetry-disabled deferred PDSR metadata.
BF16 checkpoint same-owner copy and real Mesh source/activity validation.
Mutable integration/chemistry controls admission; durable nested replay
receipt ownership, invalid selected replay preserved for diagnostic/atomic
rollback. Legacy standalone synaptic elapsed aging/resources independent
of teaching gate while externally clocked owner unchanged. Extreme-rate
sleep-pressure propagation corrected, 240 ordinary transitions exact.
DHT live-owner address consistency and signed CA3 evidence; PhaseVSA
zero-population reachability investigated without activating dynamics.
Exact VSA modular collision guards and CPU projection 1.16× (long binding
4.16× microfixture), sampled address 1.87×; owner validation cost 0.62×
honestly reported. Stable external legal-answer trie responsibilities and
EOS score margin; no training or inference-filter change in living path.
Offline dwell oracle: 96 isolated native source-coverage observations
all eventful even at one tick; not evidence of content or a deployable
one-tick policy. No new phase integrator or halting rule active.

Final selected CPU gate with SciPy import blocked: **2411 passed,
3 skipped, 15 subtests passed** in 246.75s (189 entries, PyTorch 2.16.0+cpu).
5370 collected. All 147 new selected tests pass. No G3 or GPU execution;
earlier Wave27 pilot unchanged and RUNNING at 02:16 EET.

### Wave38 — paired physical credit, original-byte rollback, observed calibration (2026-12-27 EET)

[Consolidated audit and primary literature](archive/WAVE38_SWARM_AUDIT.md).
Native source SHA `41ccf6d3ba7bb7233d4170494639c5d65341a6162bef1f6c75723499d07bae55`.
Exact 12/12 whole raw native state/receipt hashes versus Wave37. Native PV
B>1 update now uses within-example paired activity: actual erroneous
cross-example strengthening became correct depression; ordinary B1 exact.
Physical scale prewrite admission. Disk rollback checks original-byte
before-image digest, including cached receipt, rather than merely the
reread bytes. Malformed DA/ACh controls no longer consume prediction
receipt and partially mutate learning. F1 calibration actual observed
post-axis features; strict legal prefix assembler abstained on small
native capture (2/4 eventful, 12 ticks, exact restore), not evidence of
G3 language or successful transfer. Two-scale temporal age and concept
admission, proof of Laplace moment nonidentifiability.
Exact integrated leaky action endpoint diffusion corrects variance at
nonzero sigma (2000× high-leak actual witness; deterministic default
exact). TRN/FO/HO state-neutral malformed-input admission. Chemistry
near-rate precision, attenuated gain and first-phase timing guard;
240 ordinary full telemetry receipts exact. No new phase or replay
policy. Opt-in exact sparse CPU Mesh projection isolated 1.39–4.48×;
full Mesh timing not reliable, default stays dense.
Explicit safety costs and unresolved legacy baseline failures documented.

Final selected gate with SciPy import blocked: **2522 passed, 3 skipped,
15 subtests passed** in 234.55s, 198 entries, 5481 collected
(PyTorch 2.16.0+cpu). One initial integration diagnostic mismatch
corrected; restarted full gate on final source. No G3 or GPU execution;
Wave27 pilot unchanged and RUNNING at 02:16 EET.

### ZANO selective promotion — reference kernels only (2026-12-27 EET)

Candidate `research/zano-neurodynamics` at
`1c53820a688e066c67ec6a45eadcece232fb2c63`, audited against main
`7f90db75f66a0c2e69008d38b5e4339362fdba3f`. Accepted mathematical
references, not a new active physiology:

- `ziwago/core/predictive_plasticity_budget.py`: normalized load forecast
  and fractional common-cost proposal with stable ties. Exact rational
  bookkeeping of represented binary64 values; no ATP debit, no weight
  write, no new clock, no hot-path claim. 1000 randomized exact budget
  checks, 100 independent vertex-enumeration optimality checks,
  extreme costs and invalid inputs.
- `ziwago/chemistry/receptor_kinetics.py`: exact scalar held-concentration
  reversible binding; 500 analytic/semigroup checks and parameter
  admission. No substitute for native H2S occupancy or NMDA actuator.

Independent ordinary-reference crosscheck (1000 arms per operator):
max allocation delta 1.55e-15, predicted charge delta 2.22e-16,
forecast and binding exactly equal to candidate. Explicit native shadow
probe reads actual chemistry but uses synthetic proposals and does not
mutate the exported full runtime state. Paired small native Flat runs
(seeds 17/29/53, initial + four awake ticks, fixed weights) preserved
15/15 full exported runtime-state SHA-256 hashes against base main.
No default import/call path, configuration, checkpoint, weight, trainer,
or G3/GPU change. Current independently pinned Wave28b replay is untouched.

Remaining candidate mechanisms and their native admission criteria are
tracked in [issue #17](https://github.com/GitMaxer/lane1beta/issues/17);
the research branch is retained. The candidate's own 122 PASS/one CUDA
SKIP and 10,800 scalar/tensor ticks establish only prototype behavior.

Promotion gate on PyTorch 2.16.0+cpu: 158 focused tests passed;
6835 tests collected; completed selected 220-entry CI CPU contract gate
**2887 passed, 8 skipped, 15 subtests passed** (117.79 s). Initial CLI
failure was caused by isolated Python dropping a target-only PYTHONPATH;
with dependencies installed via the local venv, the isolated CLI test and
entire selected gate passed. No source change was needed.

## Deep Research V — research branch references (2026-12-27 EET)

Base main: 22816b81c119e959197e725738e33077202fbba5. The research branch
implements A–J isolated reference kernels and read-only CA3/SLL adapters.
An explicit --research-shadow option in the stepwise Mesh reliability probe
adds ancestry/frontier observations without changing the existing behavior.
No new runtime owner, checkpoint format change, gate on, weight write,
native free-generation claim or release admission.

Initial cloud CPU focused test command:
tests/test_deep_research_v.py, tests/test_mesh_source_reliability_contract.py,
tests/test_coincidence_sll.py, tests/test_ca3_batch.py = 49 passed (2.31 s),
one unrelated installed anyio/pytest deprecation warning. Python 3.12.16,
torch 2.6.0+cpu, NumPy 2.3.5; this differs from the owner's Windows/GPU
environment. The CA3 and SLL checks use small native owner fixtures, not a
full G3, private corpus, current master checkpoint or GPU benchmark.

### Deep Research V controlled arms / independent replication

- Focused: **52 passed** (24 new reference/adapter cases plus 28 existing)
  in 2.18 s. Additional current Night/Wave Mesh admission, memory, physics,
  VTE, projection, delivery and generation receipt suite: **186 passed**
  in 11.31 s. No overlapping selected files; 238 passing targeted cases.
- Expanded legacy comparison before the final receipt-reload test: branch
  120 passed, 15 failed, 9 errors, 14 subtests passed; clean base 97 passed,
  15 failed, 9 errors, 14 subtests passed. The same 24 test node IDs failed
  or errored on both. Missing data/gpt2/vocab.json accounts for 9 errors;
  other failures include old fixtures missing neuromodulatory reference
  and legacy Mesh credit expectations. Do not claim a green full suite.
- Default tiny fixture cross-checkout byte-identical receipts: 15/15 across
  seeds 42–46 and three token positions, after normalizing exactly 12
  process-local pointer/identity slots in the apical cache per snapshot.
  Without normalization raw full snapshot digests differ; score/context/
  events/L5/token order were identical even before normalization.
- Native controls: matched-state sham exact native score parity; duplicate
  increments cue contribution count; rotation preserves norm; outside
  evaluation fails before advancing; weights and RNG restored. This is a
  fixture, not a held-out speech evaluation.
- Reference replication: five PCG64 seeds, 680 rows. A, four correlated
  copies under shifted noise: equal 72.192%, independent precision 75.056%,
  provenance GLS 86.764% (25,000 examples for that condition).
  B, p=.15: ordinary delta spill RMSE 1.67248; unbounded projection near
  zero, clipped projection .04009, bounded least squares .01032 with
  edit RMSE .03190; only 2/5 strict projection admissions. At p=.05 and
  p=.01, 0/5 admitted, explicitly rejecting impossible or out-of-box edits.
  I, 160 queries per precision: exact reference 160/160 for each 8/6/4-bit;
  mean candidate counts 1.6125 / 7.2375 / 438.4 out of 2048. No runtime
  speedup or hardware FP certificate claim.

Full native G3/checkpoint/corpus/GPU acceptance remains unperformed.

### Deep Research V — real small CA3 component, negative findings

Five seeds, 32 CA3 nodes, 8 stored key/value pairs, 180 arm/encoding/seed
records, no G3. All initial writes use actual ca3_store_pair and all
readouts actual ca3_retrieve. Only the cloned association matrix changes;
auto and sequence matrices and original owner remain unchanged.

| Input | Flip p | Arm | Current correct /5 | Protected /35 |
|---|---:|---|---:|---:|
| bipolar | .5 | unchanged | 0 | 35 |
| bipolar | .5 | row delta | 4 | 35 |
| bipolar | .5 | strict projection or abstain | 4 | 35 |
| bipolar | .15 | unchanged | 0 | 17 |
| bipolar | .15 | row delta | 5 | 26 |
| bipolar | .15 | strict projection or abstain | 4 | 17 |
| bipolar | .05 | unchanged | 0 | 4 |
| bipolar | .05 | row delta | 4 | 9 |
| bipolar | .05 | strict projection or abstain | 0 | 4 |
| binary | .5 | unchanged | 0 | 33 |
| binary | .5 | row delta | 1 | 32 |
| binary | .5 | strict projection or abstain | 1 | 31 |
| binary | .15 | bounded LS | 3 | 20 |
| binary | .05 | bounded LS | 3 | 5 |

Strict projection admissions 5/5, 4/5, 0/5 for p=.5/.15/.05.
At p=.15 ordinary delta gives better observed bipolar recurrence retention
than strict projection despite the latter protecting the raw linear map.
Binary cues are notably harder. Therefore this evidence rejects automatic
promotion of constrained projection as the live default. Next establish
the actual DG population/role and version separation before proposing a
native update, with matched held-out recurrent and speech tests.

Read-only native DG geometry: 5 seeds, default 64/256/128 configuration, 32
correlated fixture inputs per seed, 20 records. Mean counts of distinct raw,
DG and informative feedforward CA3 codes respectively:
p=.5: 32/32/32; p=.15: 32/32/32; p=.05: 31/31/31;
p=.01: 15.4/15.4/15.4. At p=.15 DG mean pair cosine .0234,
CA3 .1103; at p=.01 .3146 and .3652 respectively. Thus current native
EC/DG nonlinear encoding separates the *distinct synthetic inputs* well
in this fixture, but identical inputs necessarily collide. Do not duplicate
the native DG by default; investigate whether actual role/version identity
is observable. No DG usage debit, owner change or native recurrent/speech
claim from the geometry test.

Final focused test set: **55 passed**, plus the preceding disjoint 186
current Night/Wave selected tests = **241 targeted passing test cases**.
Only the research branch is published. No G3/master release.

## Deep Research V.2 — native version / shared-source route

Research branch continuation after b796a7d. Added exact native episode
binding + data-only pinned manifest, explicit bitemporal pre-Mesh version
filter, calibration-receipt-bound replay planning and observed-adjacency
successor feature proposals. Neither version nor replay metadata generates
answer text. No default live execution, owner write, new checkpoint layout,
full G3, or master mutation.

Native DHT/PPR + CA3 continuation test (5 seeds, 8 families × 3 versions,
200 query cases, 40 per time setting):

| World time | Known time | Expected positive /40 (base / gated) | Unique expected owner /40 (base / gated) | Other positive owner incidences (base / gated) |
|---:|---:|---:|---:|---:|
| 0 | 3 | 40 / 40 | 0 / 40 | 154 / 0 |
| 2 | 1 | 40 / 40 | 0 / 40 | 154 / 0 |
| 2 | 2 | 40 / 40 | 0 / 40 | 154 / 0 |
| 2 | 3 | 40 / 40 | 0 / 40 | 154 / 0 |
| 2 | 0 | 0 / 0 | 0 / 0 | 194 / 0 |

All 160 known cases select an already-recalled, independently attested
expected native owner; all 40 unknown cases abstain. Baseline already gave
the expected token a positive vote in all known cases; the gain is removal
of competing owner incidences (616 known, 194 unknown), not an increase in
retrieval recall or proof of correct text. This is a deliberately constructed
address-collision test with oracle version/scope metadata, including A->B->A.
Native score of every surviving vote is unchanged; no missing ID is injected.
The exact digests of the read-only dual hippocampus before/after matched.
Separate tests check unknown/scope mismatch, expired validity, historical
known time, conflicts, unrecalled selected version, tamper, missing context,
alias owner, eviction, and contradictory chronology.

Native TDR/episodic path: actual max-vote contributing owner 1 is observed
in retained episodic and TDR pool-C rank-supported vectors, so their common
origin is measurable, not presumed. Turning off pool C alone removes that
TDR ancestry while episodic owner 1 persists. Opt-in trace score, event
counts and L5 match the non-traced branch; no reliability gate activated.
Replay and successor previews pass only exact attested owner/scope/time
receipts; no actual sleep or graph writes.

Expanded targeted CPU suite: 319 passed, 1 installed anyio/pytest
deprecation warning. The default tiny native fixture still matches 15/15
cross-checkout receipts after normalization of exactly the documented
process-local apical cache identity/pointer slots. Real G3 free rollouts,
version/scope extraction from real queries, calibration and live admission
remain unperformed.

## Deep Research V.3 — label-free shared-cue dose and calibrated veto

Added measured partial rank-support interval, fixed 2x2 factorial native
pre-Mesh intervention, overlap gain applied after source normalization,
same-snapshot six-arm receiver capture, disjoint family calibration and
heldout non-regression veto, plus executable native probe/export evaluator.
No default activation or post-Mesh score path. Missing observed ancestry
keeps the normal gain; no inference-time target is provided.

Pilot on native tiny event fixture (seeds 42–46, NLL-only): mean paired
NLL -0.004256, top-1 -5 percentage points. The pilot used the target-token
embedding as one component of the synthetic query to give the class
signal. That is an artificially favorable cue and is excluded from the
final independent-centroid evidence. It motivated a rank non-regression
criterion, not a promotion claim. The stricter fixture replaces the
class signal with separately seeded random centroids unrelated to the
native output-token embeddings; label is only used after forward for
training or evaluation. Both policies are re-evaluated in that design.

Final redesigned independent-centroid fixture: class centroids are random
and independent of native target-token embeddings. Per five-seed series,
60 eventful train observations, 40 calibration cases, 40 heldout cases,
480 scored calibration/heldout arms. The rows below are paired heldout
results; negative NLL and mean rank deltas are favorable. Rule selection
is fit-only; alternative rank-guarded series uses different seeds, not a
controlled comparison of algorithms on the same heldout set.

| Seed | Fit rule | Lambda | Heldout NLL delta | Top-1 delta | Component decision |
|---:|---|---:|---:|---:|---|
| 42 | NLL-only | 1 | -0.021154 | +.125 | component pass |
| 43 | NLL-only | 0 | 0 | 0 | retain baseline |
| 44 | NLL-only | 1 | +0.002553 | 0 | veto NLL |
| 45 | NLL-only | .5 | +0.001830 | +.125 | veto NLL |
| 46 | NLL-only | 0 | 0 | 0 | retain baseline |
| 47 | rank-guarded | 0 | 0 | 0 | retain baseline |
| 48 | rank-guarded | 0 | 0 | 0 | retain baseline |
| 49 | rank-guarded | 0 | 0 | 0 | retain baseline |
| 50 | rank-guarded | 0 | 0 | 0 | retain baseline |
| 51 | rank-guarded | 1 | -0.011994 | +.125 | component pass |

NLL-only mean -0.003354 and top-1 +5 pp; rank-guarded independent seeds mean
-0.002399 and top-1 +2.5 pp, with four of five fit families sets choosing
the baseline. Complete heldout coverage 40/40 in both series. Mean shared
rank mass .41157/.41126; measured factorial family interaction +.02766 /
+.00464 respectively, opposite sign to the earlier embedding-cue pilot.
No universal direction of causal interaction or beneficial gain established.
Only two of four nonzero candidates pass the isolated heldout criterion;
the six baseline selections are not improvements. All release flags
remain false. These are native tiny physical events + synthetic classes +
train-only LocalProjector, not language understanding, full G3 or proof
of generalized speech.

Final selected native/reference regression suite: **336 passed**,
one installed anyio/pytest deprecation warning. The default tiny receiver
15/15 cross-checkout receipts still match after normalizing the documented
process-local apical-cache pointer/identity slots. No genuine G3 data
or private checkpoint was accessible; no production cue-gain activation.

## Deep Research V.4 — actual production closed-loop + continual learning

Research branch continuation after 01444d9. Added native production prefill
capture, strict free-sequence evaluation and paired retention metrics,
optional frozen V.3 policy binding for free rollout, and compact reversible
local projector statistics with lossless dense reconstruction / folded
support solve. No modifications to active default physiology or decoder.

Five-seed native tiny Coincidence fixture: 2 x 128 cortical cells, 516D,
full registered 32-token vocabulary, native greedy with learned EOS;
disjoint synthetic prompt families. 270 actual eventful training positions
and zero eventless, 320 actual production free rollouts, 320 learned EOS,
zero eventless rollouts, 3202 physical ticks. The existing strict native
rollout receipt verifier checks the selected raw score, prefix, natural EOS,
surface identity and physical tick continuity. No forced answer or EOS.

| Projector fit | After B: old correct /20 | After B: new /20 | After C: old /20 | After C: B /20 | After C: C /20 |
|---|---:|---:|---:|---:|---:|
| A baseline | 20 | n/a | n/a | n/a | n/a |
| New-only | 0 | 20 | 0 | 0 | 20 |
| Compact cumulative | 20 | 19 | 20 | 19 | 20 |
| New-only + protected training margins | 20 | 17 | 20 | 16 | 13 |

Cumulative retains 20/20 A and 19/19 previously learned B after C, with all
20 C. New-only loses 20/20 A after B and 20/20 learned B after C. Protected
margins retained all 90 eligible training winners at B (44 flips before,
0 after) and all 180 eligible training winners at C (120 flips before,
0 after), but closed-loop heldout B retention is only 16/17 and C
acquisition 13/20; this is direct evidence that frozen training margin
protection alone does not establish free generation or continual assimilation.

Compact cumulative state reconstructs native statistics and all W columns
bit-identically against clean rebuild for all five seeds at B and C:
10/10 update comparisons, no old features used *by compact update*.
The clean rebuild and protected arm separately retain the training captures
as oracle/reference, not part of compact ledger storage. On the tiny
fixture, dense statistics tensors 2,262,400 bytes; compact A with 3 active
columns 2,142,480 bytes; compact C with 5 active columns 2,150,768 bytes.
For the G3 dimensions 516 x 50,257 **theoretical only** FP64 Gram/cross/count
tensors are 209,993,000 bytes dense (~200.26 MiB), and with 1,000 active
columns 6,274,048 bytes compact (~5.98 MiB), ~33.47x fewer persistent
statistic tensor bytes. Does not include receipt/vocabulary metadata, full
FP32 W, dense temporary reconstruction or CUDA allocator costs. Not a
measured G3 RAM/VRAM or wall-time gain.

One additional fresh seed-42 revision trial supplied the exact previously
consumed teaching receipt, removed it, and appended a physically captured
new teacher sequence: 19 used receipt IDs, 18 active; clean-rebuild W within
7.28e-12 max absolute error after subtraction, not bit-identical. Original
compact ledger digest preserved. This is statistical correction, not
heldout revised-fact generation. No master weights, production corpus,
full G3, online native synaptic learning or independent free-language
acceptance were evaluated.

Final seed-42 revision/solver rerun: folded compact support expanded to
the full native projector with max weight error 0 (bit-identical in this
fixture), no full dense RHS allocated in the folded solve. The independent
revision check again gave max W error 7.28e-12. Existing dense update
temporaries remain; no hardware speed claim.

Targeted expanded CPU regressions: **375 passed**; final focused suite
after folded solver/explicit metadata guards: **58 passed**, one installed
anyio/pytest deprecation warning. These overlap and must not be added.
Default tiny native cross-checkout receipts still 15/15 after documented
process-local apical-cache pointer/identity normalization. Research-only,
no active G3 release.

## Deep Research V.5 — native novel-pair composition (CPU fixture)

A predeclared matched three-arm comparison, seeds 42–46, on real
Coincidence SLL 2 x 128 / 516D, entire 32-token stand-in vocabulary. 132
teaching cases per arm, 44 per sequential stage, 396 active training
positions per arm; total **5,940** training positions, **17,820** training
physical ticks, zero eventless. 5,280 strict free rollouts, 66,171 physical
ticks, 2,691 learned-EOS rollouts, zero eventless rollouts. All 45 compact
cumulative projector comparisons bit-identical against clean rebuild of
the same physical captures. No G3 weights, production corpus, release or
external output routing.

Each reserve contains 11 never-trained unordered cue pairs, both orders
and both operations (44 sequences, 22 same-bag order pairs, 22 same-input-order
operation contrasts, 11 four-case families). Results below aggregate 5
matched seeds; denominators are not independent natural-language samples.

| Query path | Development exact /220 | Reserve exact /220 | Reserve order pairs /110 | Reserve operation pairs /110 | Reserve all-four /55 | Reserve learned EOS /220 |
|---|---:|---:|---:|---:|---:|---:|
| Native | 24 | 23 (10.45%) | 1 | 1 | 0 | 105 |
| Consistent ordered residual | 198 | 188 (85.45%) | 82 | 80 | 31 | 213 |
| Matched-angle control | 201 | 199 (90.45%) | 92 | 89 | 37 | 216 |

Reserve exact per seed native [5,2,8,6,2], consistent [37,36,35,39,41],
angle [41,37,40,40,41]. Both ordered arms improve on native on all five
seeds. Angle beats consistent on four, ties on one; **cannot claim that
the specific matched preparatory direction is necessary**. Both ordered
arms share the same ordered answer pole, with different physical prep.
Ablate shared ordered answer pole separately before attributing the effect
to preparation dynamics. Mean L2 between physical first-token features
for same-bag reversed training inputs: native 0.08176, consistent 1.22335,
angle control 1.19088 (none exactly equal; native is not strictly
bag-invariant). Identical full decision sequences on reserve reversal
contrasts: 77/110 native, 1/110 consistent, 0/110 angle. Correct unordered
output bag ending in EOS: 42,189,199; wrong order within those 19,1,0.

**Retention veto:** known-pair tests change only wrapper from tag0 to
untrained tag1. After A, native 0/220, consistent 145/220, angle 124/220;
after C, native 0/220, consistent 43/220 (39 of 145 old correct retained;
106 lost, 4 newly correct), angle 53/220 (40 of 124 retained; 84 lost,
13 newly correct). For B after C, consistent 12/69 previous correct retained
(57 lost, 21 new); angle 13/65 retained (52 lost, 25 new). No claim of
continual acquisition across the nuisance shift; zero baseline native
retention is undefined. Unseen-pair reserve shares training wrapper
and must not be conflated with robust context invariance. Next prospective
test: balance multiple wrappers during teaching, separate unseen-wrapper
and unseen-pair axes, fit prompt-only phase calibration with new reserved
seeds, and require paired retention before any activation.

Native raw responses example seed 42, COPY:
`copy cue0 cue5 tag0` expected `out7 out6`, native `out6 out7`;
`copy cue5 cue0 tag0` expected `out6 out7`, native `out6 out7`.
Both ordered arms return `out7 out6` then `out6 out7`, with raw learned EOS
and 11 physical ticks each. Source: `reports/research/composition_v5/rollouts.csv`,
columns `prompt`, `decision_ids`, `observed_output`, `finish_reason`.
Every free rollout, including incorrect/unfinished outputs, is retained
in that CSV; `summary.json` contains per-seed stage metrics, order/operator
contrasts, physical counts and retention. Raw physical trace and full logits
are not stored in the compact evidence export; rerun the probe for full
per-decision diagnostic receipts. Each arm used 12 active output columns:
2,179,776 compact vs 2,262,400 dense persistent tensor bytes; archived
feature rows cost a separate 817,344 bytes per arm (not part of ledger).
No resource claim for G3. All results remain research-only.

Reproduce:
`python tools/probes/deep_research_v_composition.py --output /tmp/composition-v5.json --evidence-dir /tmp/composition-v5-evidence`.

Regression sweep: 118 passed, 3 skipped, 6 failed, 9 setup errors (11
subtests passed, installed anyio/pytest deprecation warning). The same six
V19 legacy test IDs and nine GPT-2 asset setup error IDs reproduce on the
unchanged main checkout (19 V19 passed); five failures lack a physiology
reference and one expects an apical change, nine need absent local GPT-2
assets. No new failure observed in this selected sweep. All new composition
tests pass, including actual opt-in modes, same-bag invariant null,
split leakage, inconsistent receipts and exact rollback. Cross-checkout
default tiny native parity 15/15 with documented process-local pointer
normalization. This is not a full test-suite pass or G3 validation.

## Deep Research V.6 — crossed wrapper diagnosis and context consistency ridge

Fresh panel seeds 57–59, randomized sensory/output ID inventory and
pair-offset ordering, actual tiny 2 x 128 / 516D Coincidence SLL using the
previously examined angle-control query path. Three sequential stages,
44 teaching intents each and two wrapper variants. 792 physical capture
cases, 2,376 eventful training positions, 7,128 training ticks, zero eventless.
The single-wrapper subset receives half those captures; multi and ridge
receive exactly the same observations, captured at the preceding ordinary
multi owner. 6,336 actual native free rollouts, 73,074 physical ticks, 5,434
learned-EOS rollouts, zero eventless. No weights, corpus or G3 release.

### Crossed novelty results after C

| Fit | Seen/familiar /396 | Seen/new wrapper /396 | Novel reserve/familiar /132 | Novel reserve/new wrapper /132 | Both reserve wrappers exact /132 |
|---|---:|---:|---:|---:|---:|
| Single-wrapper (half data) | 396 | 19 | 115 | 3 (2.27%) | 3 |
| Ordinary multi-wrapper | 396 | 172 | 129 | 36 (27.27%) | 35 |
| Matched context ridge, λ=1 | 396 | 199 | 129 | 49 (37.12%) | 48 |

Seen/familiar is intentional exact training-prompt diagnostic, **not**
independent language competence. Novel/shifted is new pair AND unseen
wrapper; same label inventory but neither pair nor wrapper was fitted.
Per seed novel/shifted exact: single [0,1,2], multi [14,4,18], ridge
[20,6,23]; paired ridge improvement over equal-data multi on all three.
Novel/familiar exact: multi [43,44,42], ridge [42,44,43]; aggregate equal
does not imply no case loss. Reserve shifted both-order contrasts /66:
0,6,12; operator contrasts /66: 0,7,9; all-four families /33: 0,0,0.
Native learned EOS on shifted reserve /132: 40,119,124. This is meaningful
but incomplete cross-context composition, not robust abstraction.

At acquisition (A), familiar seen 132/132 in each arm, unseen wrapper
61/132 single, 32/132 multi, 30/132 ridge. Therefore context fragility existed
even before further teaching. After C, all 132/132 A and 132/132 B familiar
cases in each arm retained, so the prior wrapper-shifted loss is not simply
ordinary same-context forgetting. Shifted A retention (retained/baseline):
5/61 single, 24/32 multi, 24/30 ridge; shifted B 1/13, 20/27, 27/34,
respectively. Newly correct shifted A/B cases: 1/4, 34/37, 43/40,
respectively. Both robustness and longitudinal shifted retention remain
distinct; no arm meets an all-old-competence criterion.

### Mechanism and veto

The attached readout is not modified: the detached consistency solver
uses the same active compact C/counts and adds DᵀD to G+ridge I from
fully aligned, active native teaching receipts only. All 396 contrast
rows per seed after C were available; no eventless pair suppressed.
Final mean squared all-column logit discrepancy (ordinary → ridge)
seed 57: 0.09177→0.04487; 58: 0.08728→0.04224; 59: 0.09527→0.04503.
Nine λ=0 comparisons agree with native ordinary at tolerance (max W
error 2.91e-11, **not bit identity**). Contrast Gram is a separate 2,130,048
FP64 tensor bytes at 516D, not an extra dense vocabulary RHS; ordinary
compact persistent statistic tensors 2,179,776 bytes, excludes metadata,
full W, archived rows, temporary solves and peak memory. The reduction in
training gap does not prove free invariance. Conservative gate **0/3
pass**, including shifted retention losses, seed 57 lost familiar reserve
case and previously correct shifted/known receipts. No automatic activation.

Raw example seed 57 reserve unseen wrapper:
`swap cue8 cue3 tag2`, gold IDs 10 25 31. Single outputs
`out7 out7 out3 out8` (budget); multi `out8 out7 out3` (learned EOS);
ridge `out8 out7` (learned EOS, correct). Full exact surface/ID responses
including regressions and physical metrics preserved in
`reports/research/context_v6/rollouts.csv`; stage/seed paired counts,
regularization receipts and explicit vetoes in `summary.json`.
No hidden rejection, label injection or output repair. Next prospective
mechanism: train-only estimates of position-specific nuisance variation
from matched input wrappers (a sensory reliability/quotient intervention
before native temporal transmission), with frozen independent reserve and
role-order preservation checks. Do not select or tune on the V.6 reserve.

Reproduce:
`python tools/probes/deep_research_v_context.py --output /tmp/context-v6.json --evidence-dir /tmp/context-v6-evidence`.

Targeted research/role/native regression suite: **104 passed, 3 skipped**,
one installed anyio/pytest deprecation warning. Full G3 and all historical
suites are not evaluated.

Explicit regression, seed 57 familiar reserve: `copy cue5 cue10 tag0`,
expected and ordinary multi IDs 1 15 31 (`out1 out3`); ridge IDs 15 1 31
(`out3 out1`), both learned EOS. The matched gate catches the role-order
loss despite equal pooled familiar accuracy. Default tiny cross-checkout
parity 15/15 with normalized process-local identity slots; production
default untouched.

## Deep Research V.7 — native input-pair site reliability

Fresh seeds 67–69, new token identities, new pair offsets, wrapper positions
3,0,1 (zero-indexed), actual tiny 2 x 128 / 516D Coincidence SLL. Freeze
A's 44 same-intent paired *prompts* only; profile learned masks respectively
[1,1,1,0], [0,1,1,1], [1,0,1,1]. No target or answer representation enters
site calibration; alignment and input-pair equivalence are supervised
scaffolds. The explicit read-only sensory_unit and sensory_reliability
modes use the same physical CA3/ordered-residual route, one pole, no
decoder-logit intervention. Original prompt retained for dialogue and
grounding. Ordinary training API and non-evaluation live generation reject
these modes. Native training capture temporarily uses production prefill,
then physical teacher-only row observations and complete rollback.

Per arm, 792 actual physical teaching captures, 2,376 eventful positions,
7,128 training ticks, zero eventless. Unit used all 792; reliability
produced **396/396 identical paired physical feature sequences AND
prefill digests**, so only 396 unique captures / 1,188 eventful rows were
consumed to avoid double counting. Unit 0/396 equal. Equal physical
capture budget, different effective statistical sample budget, independent
per-arm cumulative owner; no claim of matching unique observations.
Across both arms 4,488 native free rollouts, 51,741 physical ticks, 3,783
learned-EOS rollouts, zero eventless rollouts.

| Fit | Seen/familiar /396 | Seen/new wrapper /396 | Novel/familiar /132 | Novel/new wrapper /132 | Both wrappers correct /132 |
|---|---:|---:|---:|---:|---:|
| Unweighted sensory unit | 396 | 91 | 126 (95.45%) | 20 (15.15%) | 20 |
| Learned reliability | 396 | 396 | 79 (59.85%) | 79 (59.85%) | 79 |

Reserve exact per seed familiar->shifted unit: [44->9, 38->1, 44->10];
reliability: [34->34, 14->14, 31->31]. Identical chosen pole, ordered
raw pole AND free decision sequence on all 132/132 matched reserve wrapper
pairs for reliability; zero matched poles and only 20/132 identical
decision sequences in unit. **Equivalence is not correctness**: exactly
53/132 invariant reserve pairs are wrong in both contexts. Shifted reserve
order contrasts /66: 2 unit vs 25 reliability, operator contrasts /66:
2 vs 28, all-four /33: 0 vs 5. Familiar reserve order contrasts 60 vs 25.
Learned EOS familiar/shifted reserve: 132/65 unit, 116/116 reliability.

Known familiar A/B 132/132 each remain exact from acquisition through C
in both arms (explicitly in-sample). Known unseen-wrapper A/B each
132/132 retained in reliability, compared to unit 13/34 A and 10/20 B.
No ordinary or contextual loss observed on these known aligned cases in
the learned arm. On deliberately relocated same-length wrapper (fixed
profile alignment violated, no selection/tuning), **0/132 exact** for
reliability vs 5/132 unit; EOS 30 vs 46. This is a fixed-frame mechanism,
not context-independent token semantics. Familiar novel-pair regressions
and relocation produce strict gate 0/3 pass. Do not activate even though
the shifted reserve exact rate increases on each seed.

Raw native gain, seed67 reserve: `copy cue0 cue2 tag0` and
`copy cue0 cue2 tag2`, gold IDs 15 25 31. Unit returns `out7 out0`
(familiar) vs `out7 out4 out10 out7` (new wrapper, token budget).
Reliability returns `out7 out0` with natural EOS in both. Raw regression:
`swap cue1 cue3 tag0`, gold IDs 4 19 31, unit `out6 out9` with EOS;
reliability `out6 out6` (4 4 31), learned EOS but wrong. This distinguishes
destructive invariance from genuine compositional success. Complete raw
outputs and pole digests are in `reports/research/sensory_v7/rollouts.csv`,
profile statistics, physical budgets, retention, gate reasons in
`summary.json`.

Next test prospectively: variable-placement boundary alignment and
dual-role minimal contrasts where the SAME symbol may be an operand or a
nuisance, identical token bags with different gold order. Compare
fixed-site masks and token blacklists against explicit marker scaffold
and held-out marker identities; the marker scaffold is an upper bound,
not general syntax. Reject loss of directional role/operation behavior.
Use new reserve families; no fitting on V.7 published outcomes.

Reproduce:
`python tools/probes/deep_research_v_sensory.py --output /tmp/sensory-v7.json --evidence-dir /tmp/sensory-v7-evidence`.

Targeted regression sweep **110 passed, 3 skipped**, one installed
anyio/pytest deprecation warning. The unit-control physical capture matches
existing angle-control within native tolerance on tested fixture. No full
G3, production corpus, release or hardware claim.

Default tiny cross-checkout receipts 15/15 remain identical after the
documented process-local pointer normalization. Research-only modes do
not enter ordinary defaults.

## Deep Research V.8 — dual-role selection and variable placement

Fresh seeds 77–79, randomized vocabulary/cue-output bijection and disjoint
operand-pair offsets, actual tiny 2 x 128 / 516D Coincidence SLL. A/B/C
each 44 teaching prompts, two independently trained matched arms, total
792 physical captures, 2,376 eventful training positions, 7,128 training
physical ticks, zero eventless. 5,016 real free rollouts including 528
inference-only controls, 59,610 physical ticks, 3,573 learned-EOS rollouts,
zero eventless. Units have the same physical capture count; no target or
answer is used in the sensor selector.

**The marker alphabet is explicitly supplied.** A taught marker pair and
an untrained but schema-known pair B are recognized; truly unknown pair C
is not supplied. Dynamic boundary selection removes the marked span,
preserves every other token in relative order, and sends the reversible
canonical sensory view through existing native CA3, ordered residual,
temporal transmission, angle-control prep and SLL. It never treats a token
identity as intrinsically irrelevant. No new decoder, no output rewriting.
Same-bag role-swaps replace a real operand by the former marked cue;
COPY/SWAP targets change accordingly. The scaffold is not a learned parser.

### Novel operand-pair reserve after C (132 cases/cell, 66 role contrasts)

| Placement / marker | Native unit exact | Dynamic boundary exact | Dynamic both-role exact /66 | Dynamic learned EOS /132 |
|---|---:|---:|---:|---:|
| familiar suffix/A | 14 | 104 | 40 | 125 |
| suffix/B (projector-untrained marker) | 1 | 104 | 40 | 125 |
| before/A (new placement) | 1 | 104 | 40 | 125 |
| before/B (joint shift) | 0 | 104 | 40 | 125 |
| between/B (additional placement) | 0 | 104 | 40 | 125 |
| before/C (unknown to schema, fallback) | 0 | 0 | 0 | 38 |

104/132 = 78.79% exact for each supported cell; per-seed [34,36,34].
Across each of the four supported changed placements/markers, 132/132
matched familiar vs changed prompts have identical chosen pole and actual
free decision sequence, 104/132 both exact. Raw unit 0/132 equal chosen
poles and 0–2 equal outputs depending cell. All 66/66 meaning-changing
same-bag role contrasts have different chosen poles in dynamic (and unit)
path; dynamic solves both native EOS outputs in 40/66, both COPY/SWAP in
42/66, all four family members in 12/33. This distinguishes invariance from
destructive collapse. At no point do these synthetic pair metrics imply
general language.

After C familiar seen 396/396 in both arms (explicitly in-sample);
joint-shift seen 0/396 unit vs 396/396 dynamic. For each of A and B after
C dynamic retains 132/132 familiar and 132/132 joint-shift cases previously
correct immediately after teaching; unit familiar 132/132 but joint
shift 0/2 A and no prior competence B. Separate control measurement:
**fixed-site** on the exact dynamic W obtains 104/132 familiar, 0/132
shifted; **global lexical blacklist** on that W collapses all 66/66
same-bag role contrasts, with zero distinct chosen poles, zero exact
sequences both familiar and shifted. These controls are inference-only
ablations, not independently trained alternatives. They show why token
identity alone or a fixed position is insufficient when the same cue can
be a true operand or nuisance.

Narrow supported-scaffold gate 2/3 (seeds 78,79); seed77 loses one
previously correct unit familiar reserve case, unit `copy cue9 cue10 [ cue0 ]`
expected/actual IDs 8 26 31 (`out2 out1`); dynamic gives 8 24 31
(`out2 out9`) learned EOS but wrong. Broad gate **0/3**: all 132
before/C cases explicitly fall back to original input; 0/132 exact, not
hidden or scored as recognized. Role-marker discovery, true variable
syntax and full G3 therefore remain unresolved. No automatic activation.

Raw gain, seed77: `copy cue0 cue1 [ cue2 ]` and `{ cue2 } copy cue0 cue1`,
gold 17 11 31. Unit raw responses `out8 out5 out0 out8` (budget) and
`out0 out5 out1` (learned EOS). Dynamic `out7 out6` (17 11 31) in both.
Every raw response, fallback reason, selected token positions and
chosen-pole digest is preserved in
`reports/research/dual_role_v8/rollouts.csv`; per-seed gates and
longitudinal metrics in `summary.json`.
Next prospective mechanism: input-pair driven discovery of boundary and
alignment identities using variable placement and same-token dual-role
contrasts, including genuinely unseen marker identity. Do not tune on
the exposed V.8 reserve.

Reproduce:
`python tools/probes/deep_research_v_dual_role.py --output /tmp/dual-role-v8.json --evidence-dir /tmp/dual-role-v8-evidence`.

Meaning-changing same-bag counterexample, seed77:
`copy cue0 cue1 [ cue2 ]` → `out7 out6` (17 11 31);
`copy cue2 cue1 [ cue0 ]` → `out3 out6` (7 11 31).
Both actual dynamic responses match with learned EOS while the cue
identity exchanges its operand/nuisance role. This is native behavior
under explicit marker boundaries, not answer routing.

Targeted research/role/native regression suite: **114 passed, 3 skipped**,
one installed anyio/pytest deprecation warning. Full G3 and historical
full suite not evaluated.

Default tiny cross-checkout receipts 15/15 remain identical with the
documented process-local identity normalization. All new role modes
default off. Review request [issue #20](https://github.com/GitMaxer/lane1beta/issues/20)
covers the frozen V.1–V.7 SHA, not this subsequent V.8 wave.

## Deep Research V.9 — input-only discovery and frozen-W marker transfer

Fresh seeds 87–91, new randomized token identities and disjoint directed
operand-pair offsets, actual tiny 2 x 128 / 516D Coincidence SLL. Unlike
V.8, the discovery function receives **no supplied marker IDs**. From 44
equivalent stage-A input pairs (3-token marked suffix vs 4-token marked
prefix span), choose unique maximum ordered retained sequence via bounded
contiguous deletion. Repeated distinct retained-sequence support identifies
both marker pairs **5/5 seeds**, 44 distinct supports per pair. Endpoint
identities evaluated against fixture truth only after discovery. Positive
pairs provide weak equivalence supervision; contiguous-span hypothesis and
distinct-marker scaffold still explicit. No operation semantics/answer,
target embedding or reserve label in calibration.

After sequential A/B/C native projector teaching, learn the previously
unknown marker C from **four input-only pairs** (one per four families in
a development offset disjoint from reserve operand pairs), known A
suffix one payload vs new C suffix two payloads. Both endpoint pairs
recovered, 4 distinct remainder supports each, C identity exact 5/5.
Install only extended pinned sensory profile; actual native projector
digest unchanged 5/5, exact full owner digest restored by toggling profile
back and forward. No training/readout update after C, no reserve
input used in calibration. Marker C becomes calibrated at input, remains
absent from native readout teaching. Not zero-shot marker inference.

### Fixed native projector, novel operand-pair reserve (220 cases/cell)

| Input placement/identity/payload count | Before C calibration | After C calibration | Before/after fallback |
|---|---:|---:|---:|
| suffix/A/1 | 167 | 167 | 0 / 0 |
| suffix/B/1 | 167 | 167 | 0 / 0 |
| before/A/2 | 167 | 167 | 0 / 0 |
| before/B/2 | 167 | 167 | 0 / 0 |
| between/B/3 | 167 | 167 | 0 / 0 |
| before/C/2 | 0 | **167 (75.91%)** | 220 / 0 |
| between/C/3 | 3 | **167 (75.91%)** | 220 / 0 |

Per seed C heldout exact before placement: [0,0,0,0,0] -> [28,33,36,35,35];
between placement: [0,1,1,1,0] -> same [28,33,36,35,35]. The new C
calibration observes suffix/2 only, so placement before and between,
longer payload 3 and all reserve operand pairs are withheld. After
calibration C retains canonical chosen pole and actual free output
equal to familiar A (220/220 matched comparisons per cell), but 53/220
still fail exact composition in all supported forms. C before/2 and
between/3 each improve from 0/110 both-role exact contrasts to 65/110;
63/110 COPY/SWAP contrast pairs and 19/55 all-four exact quadruples.
Learned EOS 29/220 -> 203/220 and 81/220 -> 203/220, respectively.
The three accidental pre-extension correct responses on between/C remain
classified as fallback, not inferred marker recognition.

**No measured regression on existing routes:** 1,760/1,760 old evaluated
cases preserve chosen pole and actual output IDs exactly after extension
(1,495/1,495 previously correct cases retained). All 660/660 known
training-prompt sequences are exact both familiar and joint shifted;
A/B retention 220/220 for each of the two variants per stage.
660 physical teaching captures, 1,980 eventful positions, 5,940 training
physical ticks; 5,940 free native rollouts, 67,083 physical ticks, 5,406
learned-EOS rollouts, zero eventless. No claim of independent 220 natural
language samples. Five broad component gates veto incomplete novel
composition (0/5 pass); no other measured veto in this panel.
Discovery/extension added no runtime activation or Flat default change.

Raw gain, seed87: `< cue4 cue1 > swap cue0 cue2`, gold IDs 24 21 31.
Before C discovery, fallback outputs `out6 out7 out1 out9` (13 10 16 8,
budget); after four input-only pairs, same W outputs `out10 out5`
(24 21 31), learned EOS. Negative example:
`< cue4 cue1 > copy cue0 cue2`, gold 21 24 31; after discovery
`out5 out10 out3 out5` (21 24 9 21, budget). Thus a recognized boundary
does not guarantee correct response or termination. Full raw responses
and selected positions in `reports/research/boundary_discovery_v9/rollouts.csv`;
source/alignment digests, recovered alphabet/support, frozen-W receipts,
gates and paired preservation in `summary.json`.

Next prospective falsification: same learned boundary with distinct
semantic uses, e.g. NOTE span semantically inert vs ASOF/version or
negation span that must be preserved. Positive-note equivalences alone
cannot identify safe deletion for meaningful scopes. Fresh
same/different-intent input-pair calibration, protected-role contrasts,
risk/coverage and explicit fallback; no target labels in calibration, no
tuning on V.9 reserve. Maintain native CA3/SLL and DHT provenance
boundaries. Full G3 and natural-language corpus not evaluated.

Reproduce:
`python tools/probes/deep_research_v_discovered_boundary.py --output /tmp/discovery-v9.json --evidence-dir /tmp/discovery-v9-evidence`.

Targeted research/role/native regression suite: **118 passed, 3 skipped**,
one installed anyio/pytest deprecation warning. Calibration abstention,
ambiguous and insufficient-support negatives, exact pinned profile,
dual-role/variable-length fixture and frozen-W native marker transfer
covered by new tests.

Default tiny cross-checkout receipts 15/15 remain identical after documented
process-local pointer normalization. No main integration or release claim.

## Deep Research V.10 — protected semantic scope and informative judgments

Fresh seeds 97–99, randomized IDs and disjoint effective operand pairs
per offset. Actual tiny 2 x 128 / 516D Coincidence SLL. Controlled DSL:
NOTE context is irrelevant, SCOPE payload changes second selected operand;
COPY/SWAP retains operation semantics. Not actual ASOF version knowledge.
Both strategies first share 22 input-equivalent NOTE pairs to discover
two boundary identities. Same seeded four stage-A families and **four
additional** input judgments per scope policy: positive-only four NOTE
equivalences, informative two NOTE equivalences, one SCOPE/non-equivalence,
one equivalent SCOPE relocation. The latter explicitly selected to
distinguish marker-only and scope-aware rules, not autonomously inferred.
Neither policy sees output IDs/targets. Learned mode IDs, permission and
reference marker identity are attested, unknown/conflicting/malformed
span preserves original native input. Fixed grammar mode+one payload
token, no universal scope/parser claim.

Single W per seed taught under conservative positive-only. 396 total
physical teaching captures, 1,188 eventful teaching positions, 3,564
training ticks, zero eventless. All 396 selected teaching sensory views
agree across the two policies; 36 additional independent physical
parity captures (324 ticks) verify equal actual features/targets/ticks,
excluded from fit. Each stage evaluates unchanged native W; informative
and marker-only controls do not update it. Total 5,118 free native
rollouts, 60,105 physical ticks, 4,012 learned-EOS rollouts, zero
eventless. Separate native scope mode only read-only single-pole, standard
training and live generation reject it.

### Known versus novel behavior after C

| Fixed-W policy | Seen joint-shift exact /396 | Novel joint-shift exact /132 | Novel SCOPE exact /66 | Novel NOTE-SCOPE both exact /66 | Protected deletion /66 |
|---|---:|---:|---:|---:|---:|
| Positive-only (conservative fallback) | 199 | 11 | 0 | 0 | 0 |
| Informative scope-aware | 396 | 17 | 6 | 1 | 0 |
| Unsafe marker-only null | not run | 12 | 1 | 0 | 66 |

Known joint-shift SCOPE alone 1/198 -> 198/198, NOTE 198/198 unchanged.
Informative all 396/396 familiar known cases and 396/396 joint-shift
known cases exact (familiar is in-sample, shifted wrappers are held out).
Retains A/B 132/132 per stage for either frame, not general continual
language retention. Positive-only known familiar also 396/396; all
SCOPE cases use explicit fallback (not accepted evidence even if correct).
Informative novel familiar 17/132; same 17/132 across all five supported
placement/marker cells, paired native chosen poles and actual outputs
identical across supported frames. NOTE 11/66 and SCOPE 6/66 per cell.
This is **12.88% exact**, weak compositional acquisition even with correct
semantic selection, not an improvement over V.8/V.9 task complexity.
Only 1/66 true NOTE/SCOPE mode-contrast pairs both correct, despite
distinct chosen poles in 66/66. Candidate full gate 0/3.

### Protected span and coverage

Across five allowed reserve cells, informative and positive-only both
protect 330/330 meaningful spans (0 false deletions); unsafe marker-only
erases 330/330 and collapses all 330/330 mode-contrast output pairs,
zero distinct chosen poles. It still occasionally guesses a scope
answer (1/66 per cell); that does not make destructive deletion safe.
Independent actual retained-content-ID audit agrees with kept-position
audit on all reported cells. On unseen mode, conservative policies
fall back unchanged 66/66 with zero protected deletion, zero correct
outputs, versus unsafe marker-only deletes 66/66. On malformed spans
fallback unchanged 12/12 for both conservative policies and marker
null, no exact outputs. Repeated/nested/longer unsupported forms
explicitly reject suppression in tests.

Informative accepts both known modes 132/132 at joint reserve (17 exact),
positive-only accepts NOTE 66/132 (11 exact) and falls back on 66/132
SCOPE (0 exact). Risk among accepted cases remains high; coverage is
not correctness. Familiar policy comparison all 132/132 chosen poles
and native outputs identical. Joint shifted NOTE outputs 66/66 identical;
SCOPE six newly correct, zero lost baseline-correct cases, but elsewhere
some prior fallback-correct cases and EOS regress (see per-seed vetoes).
No gate passes full novel acquisition. Hypothesis for next wave:
insufficient per-mode directed-pair teaching coverage and/or interference
between meaningful mode features in the shared projector; existing
observations **do not establish the cause**. Test balanced doubled
operand order and within-mode vs mixed readout, native feature geometry
and condition/retention receipts on a new reserve, not tune V.10.

Raw seed97 joint novel example `{ scope cue9 } copy cue3 cue8`,
gold 9 10 31; positive-only fallback `out8 out2 out9 out2` (16 9 14 9);
unsafe deletes scope and returns `out2 out6` (9 11 31);
informative returns `out2 out5` (9 10 31), learned EOS. Failure
`{ scope cue6 } copy cue0 cue5`, gold 14 28 31; informative preserves
scope but emits 14 17 28 1 (`out9 out0 out3 out1`), token budget.
All actual outputs, scope action, protected-content/position audit,
physical ticks and explicit fallback preserved in
`reports/research/scope_v10/rollouts.csv` and `summary.json`.
No external decoder or output substitution. No production G3 activation.

Reproduce:
`python tools/probes/deep_research_v_scope.py --output /tmp/scope-v10.json --evidence-dir /tmp/scope-v10-evidence`.

Targeted regression sweep **122 passed, 3 skipped**, one installed
anyio/pytest deprecation warning. Default tiny cross-checkout receipts
15/15 remain identical after documented process-local pointer
normalization. All scope interventions default off and read-only.

## Deep Research V.11 — directional coverage × shared readout

Fresh seeds 107–109, randomized IDs, disjoint effective unordered operand
pair offsets, actual tiny 2 x 128 / 516D Coincidence SLL with V.10
informative scope selector. Expand each (a,b,n) to also (a,n,b); both mode
effective directed operand pairs now covered at each offset. Actual
native physical capture count 792 (88/stage/seed), 2,376 eventful training
positions, 7,128 training physical ticks, zero eventless. All arms use
subsets of that exact fixed captured inventory on the predeclared prior
full-shared capture owner, no per-arm on-policy capture. Full has doubled
actual coverage and data relative to sparse; sparse mass control doubles
objective mass by halving ridge, not independent samples. 5,280 strict
free native rollouts, 60,657 physical ticks, 4,498 learned-EOS rollouts,
zero eventless.

### New effective operand-pair reserve, joint marker/position shift

| Fit | Exact /264 | NOTE /132 | SCOPE /132 | Both mode contrast /132 | Native EOS /264 |
|---|---:|---:|---:|---:|---:|
| Shared sparse | 33 (12.50%) | 23 | 10 | 4 | 151 |
| Shared sparse mass only | 18 (6.82%) | 14 | 4 | 1 | 112 |
| **Shared full coverage** | **181 (68.56%)** | **114** | **67** | **57** | **264** |
| Isolated sparse (mode-oracle diagnostic) | 133 (50.38%) | 106 | 27 | 21 | 257 |
| Isolated full (mode-oracle diagnostic) | 108 (40.91%) | 87 | 21 | 17 | 204 |

Exact per seed shared sparse [13,15,5], sparse mass [6,9,3], shared full
[66,63,52], isolated sparse [45,43,45], isolated full [47,29,32].
Familiar reserve exact equals joint-shift count in every arm; all 132
matched NOTE and 132 SCOPE cases per arm preserve chosen pole and actual
decision sequence across supported frames. No fallback or protected
deletion in reserve. Shared full dual operation contrasts 66/132,
all-four exact 12/66. Full shared vs sparse on crossed reserve: 151
newly correct, three lost (NOTE gained 93/lost 2; SCOPE gained 58/lost 1).
Compared to sparse mass, gains 165 and losses 2. Compared to isolated
full, NOTE full-shared has 37 extra correct vs 10 unique isolated;
SCOPE 51 extra vs 5 unique isolated. **Interaction:** sparse isolation
substantially beats sparse shared, but at full directed coverage shared
beats isolation for both modes on all three seeds. More mass alone fails.
The additional other-mode observations and directed coverage matter;
cannot infer from this fixed panel that mixing universally helps or
that coverage is isolated from data quantity. The mode-oracle panels
install one W on a predeclared NOTE prompt group and a separate W on
SCOPE group only for experimental diagnosis, not a deployable router.

Known A crossed (both orientations) from immediately post-A to after C:
shared sparse 140/164 previously correct retained, 24 lost, 14 new;
sparse mass 136/164, 28 lost, 7 new; shared full **264/264 retained**,
zero lost; isolated sparse 132/133, one lost, 67 new; isolated full
264/264. Known A includes in-sample effective pairs, not independent novel
composition. Scope gate unchanged. Full shared strict component gate
0/3: all three incomplete novel composition; seeds107–108 also lose
some previously correct sparse/mass reserve cases. No activation.

### Physical geometry / readout-only diagnostics

Stage C NOTE numerical/effective rank and SCOPE effective rank show a
low effective spectrum despite large numerical row span; NOTE effective
ranks [16.94,16.15,18.94], SCOPE [11.44,15.04,14.34]; all-row squared
principal-angle overlap nearly 1 at tolerance (saturated, not a direct
causal interference measure). Matched position 0 overlap
[0.5972,0.6005,0.5937], position 1 [0.5620,0.5555,0.5507], position 2
[0.5575,0.5628,0.5509]; mode mean-vector cosine [0.9018,0.8842,0.8919].
Detached X@W teacher scores: all shared/isolated captured target winners
correct on each seed (396/396 per mode at full coverage, 198/198 sparse).
No isolated-correct captured winner flips in shared. Mean full shared
NOTE margin [0.747,0.715,0.732] vs isolated [0.946,0.941,0.943];
SCOPE shared [0.616,0.640,0.621] vs isolated [0.901,0.909,0.901].
Thus higher captured training margin and separation do NOT directly
predict better free generalization: mixed full has lower linear margins
yet far stronger free recall. This is native-feature linear diagnostic,
not actual temporally modulated native logits or causal proof about G3.

Raw gain, seed107 crossed reserve: `{ scope cue8 } copy cue1 cue5`,
gold 21 29 31. Shared sparse and mass `out6 out5` (22 29 31);
full shared `out0 out5` (21 29 31), learned EOS. Isolated full
`out0 out5 out8 out7` (21 29 5 11), budget. Negative example:
`{ note cue7 } swap cue3 cue10`, gold 15 28 31; sparse shared
`out10 out2` correct, full shared `out10 out10` (15 15 31), wrong.
Every raw output, family/orientation and physical ticks recorded in
`reports/research/coverage_v11/rollouts.csv`; per-seed geometry, teacher
proxy, paired diagnostics and gate in `summary.json`.

Next prospective direction: sample-efficient orientation coverage
(active/structured input-only acquisition) against equal **actual physical
capture budgets**, using independent reserves, frozen single readout,
no duplicate weighting disguised as new observations, and no
conditional output routing. If selection uses physical prefill, charge
all selection ticks as well. Full G3 transfer remains a separate gate.

Reproduce:
`python tools/probes/deep_research_v_coverage.py --output /tmp/coverage-v11.json --evidence-dir /tmp/coverage-v11-evidence`.

Targeted research/role/native regression suite: **125 passed, 3 skipped**,
one installed anyio/pytest deprecation warning. The mass-equivalence,
directed inventory, strict physical receipt and isolated offline panel
tests pass. Default tiny cross-checkout receipts 15/15 remain identical
with documented process-local identity normalization. All default
production paths stay unchanged.

## Deep Research V.12 — active input coverage at equal physical acquisition budget

Fresh seeds 117–119, V.11 complete orientation pool (88 per stage) with
new randomized symbol IDs/offsets and unchanged V.10 scope-aware selector.
Actual tiny 2 x 128 / 516D Coincidence SLL. All half arms physically
capture exactly 44 selected prompts/stage, no unselected native forwards;
full reference 88. Every selected prompt uses actual native exploratory
prefill and one-step free generation (5 physical ticks) plus actual
teacher-forced physical features (9 ticks). This charges all 14 acquisition
ticks per case, including the exploratory step subsequently rolled back.
616 ticks per half stage vs 1,232 full. Each arm independently reseeded,
captures its own previous native cumulative readout. 2,376 physical
teaching captures, 7,128 eventful positions, 21,384 teacher and 11,880
exploratory physical ticks (33,264 total acquisition), zero eventless.
All 45 compact cumulative update comparisons bit-exact vs clean native
rebuild. 5,280 strict free rollouts, 60,885 physical evaluation ticks,
4,457 learned-EOS rollouts, zero eventless.

### New effective operand-pair reserve, joint marker/position shift

| Strategy | Actual captures (3 seeds × 3 stages) | Acquisition ticks | Directional cells /396 | Exact /264 | Both mode contrast /132 | Native EOS /264 |
|---|---:|---:|---:|---:|---:|---:|
| Sparse original orientation | 396 | 5,544 | 198 | 48 (18.18%) | 4 | 156 |
| Matched random orientation | 396 | 5,544 | 294 | 39 (14.77%) | 2 | 170 |
| Structured complementary | 396 | 5,544 | 396 | 48 (18.18%) | 3 | 186 |
| Greedy input D-optimal | 396 | 5,544 | 396 | 55 (20.83%) | 12 | 194 |
| Full both ops × orientations | 792 | 11,088 | 396 | 188 (71.21%) | 69 | 264 |

Per seed exact sparse [12,18,18], random [12,11,16], structured [16,13,19],
D-optimal [17,19,19], full [56,68,64]. NOTE/SCOPE exact across seeds sparse
36/12, random 27/12, structured 27/21, D-optimal 34/21, full 108/80
(out of 132 per mode). D-optimal improves on sparse and random on all
three seeds, improves vs structured on two and ties one. Compared to
structured: 28 newly correct and 21 lost NOTE, 14 gained and 14 lost
SCOPE; net +7/264 not robust per-case retention. D-optimal reaches
only 55/188 (~29.26%) of the twice-budget full correct count: **half
sample coverage is not a substitute for complete operation×orientation
blocks**. Cannot attribute the entire gap causally to incomplete blocks
rather than data budget/on-policy path; no such claim. Full reference
has both operations for every orientation, not more directional cells.
All-five arms preserve 132/132 matched NOTE and 132/132 SCOPE chosen
poles and actual outputs across familiar vs crossed wrapper; scope
false deletion and fallback zero. Familiar novel exact equals joint,
so semantic selector invariance is not the bottleneck in this panel.

Pure input proxy: cumulative summed greedy logdet gains (3 seeds x 3
stages) sparse 275.818, random 280.981, structured 285.399,
D-optimal 286.718, full 352.162 (full uses twice samples, not matched
comparison). Selector physical ticks 0, actual cheap sensory geometry
vectors computed 396 each sparse/random/structured, 792 D-optimal/full.
No guarantee greedy global optimum or stronger native generalization.
All 45 input-only selection replays exactly match selected case IDs and
geometry Gram SHA; full selected inventories are exported in summary.
No target IDs accessed by selectors, no unselected native capture.
Bounded orientation grouping supplied by fixture, not semantic discovery.
The initial pre-reserve sparse smoke stopped on 5.55e-17 FP64 Gram
asymmetry; internal rank update was canonically symmetrized with a
bounded check (no prior repair) and complete frozen panel restarted.

Known A crossed retention (both orientations): sparse 145/166 retained
(21 lost, 18 new), random 137/149 (12 lost, 25 new), structured 134/135
(1 lost, 15 new), D-optimal 135/137 (2 lost, 21 new), full 263/264
(1 lost, 0 new). No claim that incomplete coverage retains all previous
competence. Candidate gates structured/D-optimal 0/3 each: changed
correct cases, incomplete composition, retention loss. Full twice-budget
reference is not an activation candidate.

Raw seed117 novel joint gain `{ note cue9 } copy cue2 cue6`, gold IDs
30 13 31: sparse emits `out3 out6 out3 out7` (30 13 30 3, budget);
structured `out3 out6 out7` (30 13 3 31); D-optimal and full
`out3 out6` (30 13 31), learned EOS. Raw regression
`{ note cue7 } copy cue0 cue4`, gold 17 24 31: structured and full
`out1 out2` correct, D-optimal `out5 out6` (5 13 31), incorrect learned EOS.
All exact native outputs including errors are retained in
`reports/research/active_coverage_v12/rollouts.csv`; source-pinned
selection replays, physical cost, contrasts and gates in `summary.json`.
Future experiment: equal-cost contrast-complete family block acquisition
vs dispersed one-operation-per-orientation, graph/atom coverage constraints
and fresh reserve; do not tune on V.12 exposed outcomes. No full G3 or
natural-language claim.

Targeted regression sweep **128 passed, 3 skipped**, one installed
anyio/pytest deprecation warning. New tests verify input-only selection
independent of labels, exact budget and direction coverage, determinant
lemma, asymmetric external Gram rejection and exploratory cost/rollback.
Default tiny cross-checkout receipts 15/15 remain identical after
documented process-local identity normalization. All selectors are
offline research components; no default native runtime modifications.

## Deep Research V.13 — contrast-complete graph acquisition

Fresh seeds 127–129, randomized token IDs and disjoint effective operand
pair offsets, real tiny 2 x 128 / 516D Coincidence SLL with the same
informative scope selector. One complete teaching family = all 8
mode×operation×orientation cases. Half arms 44 prompt captures/stage,
full reference 88. Input-only common-atom graph uses the intersection of
input token sets within each eight-case family minus global constant
tokens; graph cooccurrence does not encode gold operand identities.
Exact bounded graph search (2,772 complete-graph choices, 1,980 hybrid
choices/stage), greedy dispersed D-optimal comparator, and random
complete blocks. All use explicit grouped stimuli and no target/answer
values in selection. Selected prompts actually captured on each arm's
own prior native readout; no shared full physical pool.

2,376 actual teaching captures, 7,128 eventful teacher positions,
21,384 teacher and 11,880 exploratory native prefill+one-step ticks,
33,264 total acquisition physical ticks, zero eventless. All 45
compact/clean cumulative W comparisons bit identical. 45 exact target-free
selection/graph digest replays, dispersed geometry SHA also checked.
5,280 strict free production rollouts, 61,173 physical evaluation ticks,
4,386 learned EOS, zero eventless.

### New operand-pair reserve, joint marker/position shift

| Strategy | Complete / partial blocks per stage | Acquisition ticks | Exact /264 | Both orientation contrasts /132 | All-eight exact /33 | EOS /264 |
|---|---:|---:|---:|---:|---:|---:|
| Dispersed D-optimal | 0 / 11 | 5,544 | 37 (14.02%) | 3 | 0 | 199 |
| Complete random | 5 / 1 | 5,544 | 31 (11.74%) | 2 | 0 | 168 |
| Complete graph | 5 / 1 | 5,544 | 32 (12.12%) | 3 | 0 | 160 |
| Hybrid graph | 2 / 7 | 5,544 | 29 (10.98%) | 0 | 0 | 172 |
| Full reference | 11 / 0 | 11,088 | 184 (69.70%) | 69 | 2 | 263 |

Per-seed exact dispersed [16,8,13], complete random [7,10,14],
complete graph [8,10,14], hybrid [12,10,7], full [68,48,68].
NOTE/SCOPE exact across seeds /132 per mode: dispersed 19/18,
random 17/14, complete graph 17/15, hybrid 18/11, full 109/75.
Both semantic mode contrast /132: 2,0,0,0,67 respectively.
All arms same familiar and crossed reserve exact counts, all
132/132 matched NOTE and 132/132 SCOPE actual chosen pole and
native output IDs equal across supported wrappers. No scope deletion
or fallback on reserve. Full has **twice** teaching cost, not a
matched-budget competitor.

Graph objective succeeded in its narrow domain: summed current atom
coverage across nine seed/stage cells max99: dispersed99, random94,
complete-graph99, hybrid99, full99. Complete-family anchor atom coverage
max99: dispersed0, random88, complete-graph99, hybrid54, full99.
Thus graph-balanced full blocks anchor all eleven atoms in each stage
but do not generate reliable novel compositional gains. Complete graph
vs random: 25 newly exact and 24 previously exact lost (net one).
Against dispersed, graph loses five net; hybrid loses eight net. No
stable improvement from concentrating whole families. Even full
training only produces 2/33 novel all-eight closed families.

Known A crossed retention dispersed 133/133 previously correct (23 new),
random 132/134 (two lost), complete graph 133/137 (four lost),
hybrid 133/138 (five lost), full 264/264. No half-budget method meets the
strict complete-block generalization gate (candidate graph/hybrid
0/3 each). Do not equate complete raw atom coverage or closed teaching
families with complete generalization. The experiment changes family
concentration at equal physical capture budget, not an isolated proof
of the reason for its weakness.

Raw gain, seed127 joint reserve `{ note cue6 } copy cue0 cue5`, gold
27 28 31; random complete `out2 out3` (19 6 31);
graph complete `out7 out9` (27 28 31), learned EOS. Raw regression
`{ scope cue8 } copy cue2 cue7`, gold 29 30 31; dispersed `out5 out10`
correct, graph complete `out8 out5 out5 out10` (2 29 29 30),
budget; even full reference gives wrong extra token (29 23 30 31).
Complete output examples, including errors and roles, in
`reports/research/contrast_blocks_v13/rollouts.csv`; exact selected
case IDs, graph objectives/digests, physical costs and gate reasons
in `summary.json`.

Next prospective efficiency mechanism (not implemented here): avoid
recomputing the first native distribution already executed by the
production-prefill capture. Observe actual first post-distribution
feature and exact post-distribution snapshot; verify against existing
prefill-restore/teacher-recompute capture bitwise, same prefix,
coordinates, RNG, clock and physical event receipts with full rollback.
If and only if equivalent, reuse the real first observation and charge
actual physical ticks; then compare budgeted acquisition across all
first-token positions vs selected full teacher continuations. This
addresses redundant physical work rather than further changing family
subset heuristics; no surrogate rows, forced evaluation EOS or
reconstructed missing features. Use fresh panel, no tuning V.13 reserve.

Targeted regression sweep **131 passed, 3 skipped**, one installed
anyio/pytest deprecation warning. Default tiny cross-checkout receipts
15/15 remain identical after documented process-local identity
normalization. Selection and graph tooling is offline research only;
no default native runtime changes.

## Deep Research V.14 — exact production-forward reuse

**Research-only positive acquisition result**, based on V.13 `a2bf0c5`.
New opt-in `ziwago/research/reuse_prefill.py` observes the first native
post-distribution state *before* any beam choice. It restores that
state and labels the actual first feature instead of restoring the
before-distribution snapshot and physically recomputing it. Subsequent
teacher positions use their real target prefixes as before. No targets
enter production preparation or scoring; no modification to the
production runtime, master checkpoint, SLL architecture or release gate.

Fresh seeds 137, 139, 149; full 88-input familiar scope panel per stage,
three stages per seed, paired against unchanged V.13 capture path. Each
of **792/792 captures, 2,376/2,376 observed positions** matched exactly
in feature bytes, vocabulary, logits, query/prefix, actual zonal and
Mesh frame tensors and chemical inputs, raw L5, physical tick IDs,
serialized runtime/RNG state and full owner rollback. First exploratory
forward also matched first recomputation on all paired examples.
Zero eventless positions in this panel. Separate intentionally eventless
real receiver censors all three feature rows without hiding their cost;
stochastic cortical neurons, changed target continuations with identical
first observations and injected exception rollback exercised separately.

| Physical acquisition debit | V.13 legacy | V.14 reuse |
|---|---:|---:|
| Two prefill + three first forward + remaining teacher ticks | 14 (includes repeated 3) | 11 |
| Per seed/stage, 88 captures | 1,232 | 968 |
| Whole 792-capture panel | 11,088 | 8,712 |
| Actual paired validation work, both arms | 19,800 | 19,800 (combined, not savings) |

**2,376 physical ticks eliminated** at equal observed teaching data and
projector, a 21.43% reduction in candidate acquisition debit. The
TrainingCapture still accounts for 9 true observed forward ticks per
3-position sequence; 3 are reused from the production 5, plus 6 new
teacher ticks. The actual validation runs BOTH paths, charged 19,800
acquisition ticks. No wall-time, VRAM or energy reduction is claimed;
full state/receipt hashing and restoration incur real overhead.

All 9 cumulative stages have identical clean legacy/reuse W and compact
rebuild (bit-exact). Run both native projectors independently on old A
crossed at stages 1 and 3 and both novel reserve cells at stage 3.
**1,056/1,056 paired free reports exact**, 2,112 physical free rollouts,
23,232 physical ticks, 2,112 learned EOS, zero eventless. Retain all
264/264 initially exact old A cases. Novel exact per arm familiar and
crossed both 192/264 (62, 68, 62 of 88 by seed), versus identical
legacy, not a quality improvement or complete novel compositional success.
Example success seed137 `137:reserve:before:1:0:note:copy:orient0`: expected
6 23 31, both native outputs `out8 out4` (6 23 31). Failure same seed
`137:reserve:before:1:0:scope:copy:orient0`: expected 6 17 31, both
produce `out9 out4` (17 23 31), learned EOS. Identical failure is parity,
not correctness. Raw `reports/research/reuse_prefill_v14/acquisitions.jsonl`
and `rollouts.csv` (one verified equal row per pair) plus `summary.json`.

Next V.15: use the measured 5-tick first-observation + 3-tick continuation
acquisition granularity to compare broad first-position coverage and
selected real teacher continuations at *equal physical budget*. Preserve
per-position provenance including any skipped/eventless target, explicitly
charge each continuation and any repeated prefill. Compare with full-
sequence controls on a fresh panel. No fictional feature rows, future
label inputs, activation or promotion on the observed synthetic parity.
Private G3, CUDA, real BPE corpus and persistent online plasticity not
validated. `release_permitted=False` throughout.

Targeted regression sweep **140 passed** (122 research and acceleration,
18 native generation seam, rollback and causal eligibility), installed
pytest/anyio deprecation warning only. Default tiny receipt replay
15/15 identical to V.13 using the same documented process-local identity
normalization. No default-path source changes.

## Deep Research V.15 — fixed-budget positional teaching

Fresh scope seeds 163,167,173. Reuse V.14 first-distribution acquisition
for full or actual first-position-only teaching, with explicit omitted
positions and no synthetic continuation/EOS rows. Preserve nested input-
only ordering, actual tick debit, native full-vocabulary free generation
and cumulative compact exact rebuild. All 45 stages clean rebuild exact;
3,132 actual acquisitions; 5,280 free rollouts, 60,510 physical evaluation
ticks, 4,534 learned EOS, zero eventless decisions. Four matched arms
cost exactly 5,544 acquisition ticks over nine seed/stage cells.

| Arm | Inputs per stage | Observed positions over panel | Omitted positions | Joint novel reserve exact /264 | A initially correct retained | Acquisition ticks |
|---|---:|---:|---:|---:|---:|---:|
| legacy44 | 44 | 1,188 | 0 | 49 | 140/149 | 5,544 |
| reuse56 | 56 | 1,512 | 0 | 96 | 184/188 | 5,544 |
| balanced74 | 74 | 1,404 | 594 | 56 | 144/161 | 5,544 |
| broad86 | 86 | 1,332 | 990 | 25 | 106/140 | 5,544 |
| full88 (more cost) | 88 | 2,376 | 0 | 176 | 264/264 | 8,712 |

Familiar reserve exact counts equal crossed counts for each arm. Reuse56
beats legacy44 in all three seeds (15→33, 20→33, 14→30 /88), gaining 64
previously incorrect but losing 17 previously exact crossed cases. The
net +47/264 is a fixed-physical-budget gain using more complete observed
teaching sequences, not a pure isolated effect of reuse on the same
learning data (V.14 established that latter parity separately). Balanced74
beats legacy44 by seven net but trails reuse56 by 40. Broad86 loses 24
net against legacy44 and 71 against reuse56. Wider first-position coverage
by itself is not a substitute for real continuation learning. Different
exposure counts confound the source of the defect, so do not ascribe it
solely to EOS absence or prefix geometry. No arm closed an entire novel
eight-case block on any seed. No candidate passes strict gate (0/3 each);
full88 is a higher-cost and still imperfect reference, not a budget match.

Raw correct seed163 reuse56 `163:reserve:before:1:0:note:copy:orient0`:
expected and observed 21 12 31 (`out5 out9`). Raw regression same arm
`163:reserve:before:1:0:scope:swap:orient0` expected 24 21 31, observed
21 11 31 (`out5 out10`), learned EOS. Full receipt inventory, selected
positions, paired gains/losses and native raw free outputs under
`reports/research/position_budget_v15/`.

Decision: prioritize actual full continuation acquisitions with the
saved budget rather than broad first-only sampling in this tested
regime. Preserve prefix acquisition as explicit research tooling for
future tasks with separately justified position value. No production
policy, native defaults, master or checkpoints changed; G3 and actual
runtime energy remain unverified. Next V.16: transactional native
DHT/versioned knowledge commitment and old/current/revision retention.

Regression: 143 targeted tests passed; installed pytest/anyio deprecation
warning only. V.14 full observation parity tests and default native
seam/rollback/causal controls included.

## Deep Research V.16 — actual versioned native episode transactions

New `native_revision.py` applies immutable version metadata to a real
bounded CPU DualHippocampus `store_episode` transaction. Exact owner and
journal preconditions, native identity and four address binding, history
and CA3 matrix preservation, capacity refusal, full rollback with RNG on
failure. No external answer generator and no native default change.
Prior V.2 read-only route now can be populated *as new native observations
arrive* rather than binding only to a preloaded fixed fixture. The owner
is real disposable native hippocampus; metadata remains externally
attested. Revisions append, never silently overwrite old memory.

5 seed × 8 synthetic families × 3 sequential versions (20 A→B→A,
20 retrospective effective-time revisions), plus 5 independent contested
observations. **125 successful actual resident/DHT adds**, all previous
resident bytes, epoch history, DHT addresses and CA3 matrices protected
at each append; 125 final residents across five distinct owners.
No native eviction or direct synaptic update. Before capacity pressure,
5/5 actual replay capacity refusals with identical owner digests;
unit tests additionally exercise index capacity, stale precondition,
duplicate payload and failure after native mutation with exact rollback.

| Actual native evidence check | Result |
|---|---:|
| Total queries | 605 |
| Known expected version already recalled with positive evidence | 440/440 |
| Unique expected positive owner before route | 0/440 |
| Unique expected positive owner after route | 440/440 |
| Current / historical effective-time queries | 120/120 each |
| Known-before-latest (known subset) | 80/80 |
| Retroactive world-time queries | 120/120 |
| Never-known / contested / knowledge-before-first | 165/165 empty |
| Competing positive owners, all queries | 2,505 → 0 |

Example seed179 stage0 family0: actual recall IDs [0,7,1,2,3], five
positive owners, current version ID0/token100; route retains only
ID0/token100 at unchanged native vote. After independent conflicting
revision at stage3: actual recalls [0,8,16,24,7] and 5 positive owners,
route contested and returns no evidence. No claim of improved raw recall
(440/440 expected already recalled), ground-truth inference or natural
language output accuracy. Full raw writes/reads and journal manifests:
`reports/research/native_revision_v16/`. Native master and G3 untouched;
release remains forbidden. Next phase: temporal-order memory and
multiscale state with native dynamics and matched-byte controls.

Regression: 148 targeted tests passed (including 5 transactional revision
cases, previous state/retention, native seam and rollback checks); one
installed pytest/anyio deprecation warning.

## Deep Research V.17 — antisymmetric multiscale order memory

New `TemporalOrderBank` reuses a native linear trace m as one operand,
replaces one slow scale with leaky antisymmetric interaction z, preserves
seven linear channels. Fixed shift P costs no learned projection:
`z' = alpha*z + m ⊙ P(x) − P(m) ⊙ x`; evaluate previous m before new
input. Native/sham/candidate each 1,024 dynamic tensor bytes + 32 decay
coefficient bytes. Native eight-channel LaplaceBank unchanged. Candidate
and symmetric sham observe real EC input transiting native read-only
DualHippocampus ticks; exact recurrence checked each tick. No candidate
runtime injection, no learned native readout or energy claim.

Two independent five-seed panels, 10 train and 10 disjoint heldout
families per seed, both A→B / B→A with same bag and varying gaps and
common distractors. Total **34,940 actual hippocampal ticks**, 700
paired same-bag checks, 600 training observation rows, 800 heldout rows
(3,200 detached arm predictions), exact owner reset/rollback. Delay128
is outside the fitted delay set. Classification and first-event
reconstruction use the same detached data, not generated speech.

Fixed standardized ridge .1 (first panel; exact order /100 per delay):

| Arm | 0 | 8 | 32 | 128 | First-event cosine at 128 |
|---|---:|---:|---:|---:|---:|
| native | 56 | 55 | 53 | 51 | 0.0684 |
| antisymmetric | 74 | 83 | 81 | 77 | 0.4474 |
| symmetric sham | 55 | 54 | 53 | 50 | 0.0733 |
| bag | 50 | 50 | 50 | 50 | 0.2312 |

Fixed baseline regression is poorly conditioned; do NOT interpret this
large reconstruction difference as inherent native weakness. Fresh
calibrated panel, five-fold train-family-only selection of normalization
and ridge per arm for classification and vector reconstruction:

| Arm | 0 | 8 | 32 | 128 | Both orders at 128 /50 | First-event cosine at 128 |
|---|---:|---:|---:|---:|---:|---:|
| native | 89 | 74 | 57 | 51 | 1 | 0.4892 |
| antisymmetric | 95 | 85 | 78 | 69 | 20 | 0.5271 |
| symmetric sham | 88 | 75 | 58 | 51 | 1 | 0.4943 |
| bag | 50 | 50 | 50 | 50 | 0 | 0.5005 |

Thus the calibrated control removes much of the apparent short-delay
and reconstruction gap while the long-delay order benefit remains
(+18/100 at 128; 31 newly correct, 13 lost; first-event MSE .02408→.02305).
Candidate improves all aggregated heldout delay cells, but regressions
remain at every delay. Fixed panel seed211 family10 A→B, gap4 delay128:
native order score −1.5646 (wrong), anti +.34494 (correct). The candidate
is not an all-case success nor proven language physiology. Raw both
panels under `reports/research/temporal_order_v17{,_calibrated}/`, full
calibration grids in fresh summary. Do not promote until actual causal
output and retention checks on a native owner. Next V.18: local delayed
credit against exact short-trajectory reference with sign and receipt
controls.

Regression: 208 targeted tests passed, including native Laplace/temporal
invariants and unchanged native generation/rollback contracts; installed
pytest/anyio deprecation warning only.

## Deep Research V.18 — delayed signed local credit and block sensitivity

Two research-only contributions. A native delayed window binds actual
presynaptic event, GenesisSynapse drive and deterministic USNeuronPool
spikes/error to the existing native eligibility reservoir. Native clock
advances once per elapsed local tick, actual signed reward runs native
`learn` once at zero current pre/post/error, dt=0. No fabricated trace,
extra clock or duplicate credit. Stale/wrong-owner, malformed and reused
receipts rejected; injected post-write failure rolls back exact owner,
then original unconsumed receipt may be safely retried. Native already
supported delayed signed DA; the new adapter adds exact provenance and
single-use ownership. Not an active full-physiology hook.

Fresh seeds269,271,277,281,283, two native deterministic thresholds, delays
0/1/5/20, signed DA −1/0/+1. **120 native neuron observations, 900 local
synaptic clock ticks, 120 delayed teaching calls, 120/120 duplicate
refusals**. Paired DA −/+ relative to zero: 80/80 windows positive signed
alignment; 1,920/1,920 eligible contacts move in the signed direction,
zero updated masked contacts. Noneligible heterosynaptic spill is real
(max norm 8.3052e−6), so do not equate signed eligibility with exact
exclusive credit. Actual neuronal event/error receipts, native owner
before/after SHA and raw metrics in `native.csv`.

Separate smooth recurrent comparator (NOT native physiology): 5 seeds ×
2 graphs × 4 delays = 40 trajectories, 160 block-trace evaluations.
Same eight-neuron contact matrix, terminal loss, matched norm gradient
step. Full online sensitivity has 4,096 tensor bytes; block-2 has 1,024,
block-1 512, block-4 2,048. This is trace storage only—not whole training
memory or energy.

| Graph | Block | Mean gradient cosine | Mean relative error | Loss decreases |
|---|---:|---:|---:|---:|
| disconnected pairs | 1 | .9516 | .2382 | 20/20 |
| disconnected pairs | 2 | 1.0000 | 2.17e−16 | 20/20 |
| dense | 1 | .9059 | .3537 | 20/20 |
| dense | 2 | .9197 | .3332 | 20/20 |
| dense | 4 | .9329 | .2891 | 20/20 |
| dense | 8 | 1.0000 | 2.54e−16 | 20/20 |

All full traces agree with exact autograd BPTT within 1.67e−16 max
error; block-2 is exact on active disconnected pair contacts at 4× less
trace storage, but not exact in dense coupled topology. Smooth gradient
approximation is not a claim of native spiking-network training gain.
Raw `reports/research/delayed_credit_v18/`; guarded future candidate can
allocate trace blocks to actual native geometry only after true
hard-spike/mesh trajectory and old/continued learning checks.

Regression: 90 focused delayed-credit, native cortical clock, Mesh
eligibility, transactional/local credit and plasticity tests passed;
installed pytest/anyio deprecation warning only.

## Deep Research V.19 — native SWR version-safe replay write and seeding

Actual native `sleep_cycle` → existing production apical replay writer
on a disposable tiny receiver, version-aware wrapper from V.16 native
bindings. Current-only callback admits exactly the resident current
version; no fabricated recall, payload, answer or selected episode.
No writes to base/core/SLL W. Direct controlled sleep seam, not a fully
physical automatic NREM cycle. No elapsed chemistry-tick or energy claim.
Tests include closed sleep gate, historical scope, wrong/duplicate
payload and writer failure rollback. Native provenance-only transitions
accept zero in this nonadjacent synthetic inventory.

First five seeds (declared stale-priority stress, 60 native sleep windows
× 4 attempts each arm):

| Arm | Attempts | Writes current | Writes stale/contested | Current apical top1 /35 | Stale top1 | Mean current-minus-stale score |
|---|---:|---:|---:|---:|---:|---:|
| native all writer | 240 | 26 | 214 | 1 | 23 | −.14983 |
| current gate | 240 | 26 | 0 | 13 | 1 | .02968 |
| matched random writer count | 240 | 21 | 5 | 10 | 1 | .02393 |

Gate safety succeeds but native selection starves: seed311 delivered
**zero** eligible current callbacks. Thus additional fresh five seeds
with explicit **version-seeded native SWR** priority restriction;
actual native window stays contiguous, neighbor entries still gated.
All five arms 240 attempted callbacks each; same windows within native
and within seeded matched groups. Seeding policy does not bypass sleep
gate or count callback abstentions as free replacements.

| Arm | Actual writes current | Writes stale/contested | Current apical top1 /35 | Stale top1 | Mean margin |
|---|---:|---:|---:|---:|---:|
| all | 46 | 194 | 1 | 26 | −.10904 |
| current gate | 46 | 0 | 21 | 0 | .05212 |
| matched | 40 | 6 | 18 | 0 | .04552 |
| current seeded + gate | 211 | 0 | 21 | 0 | .18700 |
| seeded matched | 188 | 23 | 24 | 0 | .16803 |

Current seed priority raises useful current writes 46→211 at same 240
attempts, increasing mean margin, not exact top1 compared to same gate
without seeding. Seeded matched random actually has higher apical top1
24/35 vs 21/35; do not claim stronger generalization or pass promotion.
All arms preserve actual 35/35 historical and 35/35 current unique routed
DHT evidence plus 5/5 contested abstentions in each fresh five-seed
panel. This is native apical replay consolidation, not language free
answer accuracy; no change to default runtime or checkpoint.

Across both panels: 480 native sleep windows, 1,920 actual episode
callback attempts. Zero physical organism chemistry ticks advanced by
this direct seam; native writer costs and attempted windows reported
separately. Actual raw windows/score data in `reports/research/
versioned_sleep_v19{,_seeded}/`. Next test is observed successor map/
verification, without extrapolating stale or unsupported transitions.

Regression: 53 targeted sleep, replay qualification, memory revision,
transactional writer and tagged consolidation tests passed; installed
pytest/anyio deprecation warning only.

## Deep Research V.20 — predictive observed successor map and confirmation

Detached `ObservedSuccessorMap` learns only from actual current, uniquely
adjacent native CA3 populations with exact V.16 version ownership and
chronology. Source recalled/route validated before prediction, fit
lineages forbidden in heldout proposal. Three feature predictors:
nearest observed exemplar, ridge successor matrix and signed coordinate
permutation learned from cross-correlation with unique assignment and
hard confidence gap. Prediction is a feature only, not a decoded answer.
After all heldout proposals frozen, observe real successor stimulus and
actual separate DHT native recall. Confirmation uses at most one check,
current same-scope candidates, cosine ≥.9 / gap ≥.1 and actual adjacent
source chronology before accepting a proposed match. No external output,
DHT insertion, estimated missing observation or native mutation.

Initial three seeds359/367/373, hidden signed-permutation and nonlinear
XOR regimes, 20 observed pair calibration lineages each. All 24 heldout
source and target IDs per regime already recalled. Coordinate map
conservatively abstains on every seed at this sample size. Initial
permutation bit accuracy nearest .60482, ridge .75130; neither yields a
verified successor. XOR nearest .50521, ridge .48112, no confirmations.

Fresh independent seeds379/383/389, 40 calibration pairs per regime,
unchanged thresholds (no relaxation after initial abstention):

| Regime / method | Proposals /24 | Mean bit accuracy | Exact feature | Verified after actual next observation |
|---|---:|---:|---:|---:|
| signed permutation / nearest | 24 | .62370 | 0 | 0 |
| signed permutation / ridge | 24 | .88867 | 0 | 2 |
| signed permutation / learned coordinate | 24 | 1.0 | 24 | 24 |
| nonlinear XOR / nearest | 24 | .52214 | 0 | 0 |
| nonlinear XOR / ridge | 24 | .50391 | 0 | 0 |
| nonlinear XOR / learned coordinate | 0 | — | 0 | 0 |

Initial + larger panels: 12 independent disposable native receivers,
912 real resident observations, 360 actual calibration transition pairs,
96 unseen next-event lineages (both source and target 96/96 already
recalled), 288 arm proposals or declared abstentions. Verified 26/288
(24 exact coordinate + 2 approximate ridge feature matches), wrong
confirmed successor zero; nonlinear regime all 72 larger-panel and all
72 initial checks abstain. Ridge feature matching is approximate, not
exact target reconstruction. Separate native target stimulus verification
is confirmation after observation, not clairvoyant prediction or improved
raw retrieval. Sparse signed coordinate map succeeds only on the
synthetic transform family at sufficient calibration; cannot represent
XOR. Do not select as default architecture. Evidence in
`reports/research/successor_map_v20{,_larger}/`. No G3, physical chemistry
or free-language generation, master untouched, release forbidden.

Regression: 57 focused successor, current/historical version binding,
transactional revision and original research kernel tests passed; one
installed pytest/anyio deprecation warning.

## Cross-wave admission audit — V.15–V.20 cycle

Pinned research V.14 `0bafb85`, six published waves V.15 `5450ff5`,
V.16 `56fce15`, V.17 `5a526ed`, V.18 `506a3fd`, V.19 `53b0f06`, V.20
`da30122`. Combined **348 targeted CPU tests passed** (including a new
actual same-owner cross-wave test); installed pytest/anyio deprecation
warning only. Default tiny receipt replay 15/15 exact versus V.13 using
existing documented process-local identity normalization. All branch
changes since V.14 are research modules, probes, research tests, raw
research evidence and canonical documentation; no native default source,
checkpoint or trainer edits.

New same-owner compatibility smoke: populate actual versioned native
hippocampus; fit observed successor; run production SWR writer through
current-seeded gate; exact successor feature stays unchanged and SLL W
protected; then actual new version changes journal hash and old fitted
model fails closed on that new journal; V.14 native capture still exact
on post-sleep/post-revision receiver with full rollback. This links
specific new interfaces in one tiny owner, not a fully autonomous
closed-loop organism or proof of speech/continual learning quality.

Main independently moved during the cycle to
`1a315fda486a8a5828c61570eee869ab42735065` (merge base `22816b8`).
44 cycle files before this audit, only `docs/STATUS.md` path overlaps
changes on current main relative to merge base; file nonoverlap **does
not establish native contract compatibility**. Main's fifth selective
review explicitly reports separate exact teacher-prefix acquisition
90→51 ticks, but whole pre/post runtime state differs when crossing
free/teacher paths; cross-path reuse prohibited on that new receiver.
Our V.14 proof uses the pinned research branch and exact in-call
pre-choice boundary, not permission to override current main's rule.
Any main port requires new exact source binding, owner/clock/RNG parity
and respect for the existing prohibition. Main also has independently
qualified detached native Mesh delayed-credit experiments with ATP
tradeoffs; V.18 smooth/block and Genesis receipt tests do not subsume
those physiological/payable tests. See current main
`docs/archive/FIFTH_SELECTIVE_RESEARCH_2026-12-28.md` at the pinned SHA.

No merge/promotion attempted. Next phase is an explicit compatibility
port of safe detached mechanisms to fresh main, then actual authorized
G3/real BPE data and measured resource/causal/retention admission. Do not
activate the experimental policies just because isolated tests pass.

## Deep Research V.21 — selective receiver requalification

Main pin `5efa67e` (independent sixth-wave changes), detached and no native
source edits. [V21 experiment and reproducible selective staging](../reports/research/main_requalification_v21/README.md):
69 CPU focused tests; 75 real DHT appends, 363 diagnostic reads with exact
stock votes; 264/264 known expected positive/max support, 99/99 abstention;
10,482 hippocampal ticks, age128 order 30/60 → 38/60 at equal shadow state;
72 signed/zero local DA windows (48 signed, 1184/1184 aligned eligible
contacts); 576 DHT residents and 240 train edges in successor experiment,
signed coordinate permutation 24/24 exact/verified, XOR 24/24 abstained.
No native vote gate or teacher/free cross-path reuse port, no G3 admission,
no main merge, no default activation. V22: actual multi-event cascade
eligibility attribution, train-only comparison against matched state.

## Deep Research V.22 — measured multi-event cascade eligibility

[Report and raw native data](../reports/research/cascading_credit_v22/README.md).
Two disjoint panels: 1395 actual native Genesis eligibility increments,
35,712 local synaptic ticks, 279 stock reward calls, 144 heldout
trajectories. Equal-state five FP64 cascade/parallel comparators and
stock one FP32 trace, no new native plasticity. Initial separated
relative error .79817→.73624, cosine .74457→.87995; adjacent error
1.44581→1.81380 (worse). Fresh robust calibration separated
.92294→.76191; adjacent .78407→.82195 (still worse mean error), although
cosine improves. 9 focused CPU tests. Not promoted; 10× native state
bytes, no unknown-delay inference or language/G3 claim. V23 compress
and qualify at equal byte budgets.

## Deep Research V.23 — projected temporal credit frontier

[Report](../reports/research/projected_credit_v23/README.md). 810 new actual
native event increments, 20,736 local ticks, 162 stock reward calls; 90
train /72 heldout trajectories, 21 matched arms. Native fitted 268
tensor bytes, rank1 candidate 252 but worse both regimes. Full FP32
cascade 1340 bytes vs FP64 2680, separated error .77557→.66659 and
adjacent .79153→.72762; FP64 aggregate same to 1e-8, no byte parity.
14 focused CPU tests. No low-state projection promotion or GPU claim.
Next V24 bounded time-tagged actual singleton factor receipt.

## Deep Research V.24 — time-addressed native singleton factor log

[Report](../reports/research/factor_credit_v24/README.md). 750 actual
FP32 singleton events, varying ACh/sleep; all 750 aged-add outcomes
bit exact, 19,200 local synaptic ticks. Factor log 3 records 252 bytes
(including clock/mask digest) vs native FP32 trace 256; recent retains
119/150 exact-time targets, 31 abstentions; all-five 396 bytes 150/150.
Maximum retained relative error 4.158e-7, 0 fabricated missing
timestamps across 750 queries. Spread/hash/first worse; no inferred
reward time, no native write or activation (existing trace stays).
20 focused CPU tests; further actual batch/gated contracts required.

## Deep Research V.25 — batch/gated credit and age-density stress

[Report](../reports/research/batch_credit_v25/README.md). 360 actual
batched events, 840 neuron sample-steps, 360/360 exact aged-add,
90/90 closed gates zero. B2 rank1 mean error .06775, B4 rank2 .03712;
full factors 136/264 bytes respectively, B4 exceeds dense 256;
outer-of-means incorrect. Fresh 90 trajectories with 585 actual
singleton events at variable density/age; recent-3 33/45 at 5 events,
25/45 at 8, ages80/112 0/9 at 8. 945 new measured native increments
total, 11,880 local ticks, 26 CPU tests. No native learning activation.
Next V26 algebraic successor generalization beyond signed coordinate map.

## Deep Research V.26 — algebraic native successor

[Report](../reports/research/algebraic_successor_v26/README.md). 20
disposable owners, 2540 actual native resident episodes, 1150
calibration edges, 120 heldout trajectories. At 40 pairs sparse
bipolar monomial map solves XOR and mixed 12/12 each; exact GF2
abstains rank40. At 75 pairs rank65 GF2 solves degree3 12/12
and XOR/mixed/permutation each 12/12. Shift train-pair→test-triple
produces wrong proposals and zero verification; no false native
ID. 5 focused tests. No new recall or live generation authority.

## Deep Research V.27 — public BPE native receiver

[Report](../reports/research/public_bpe_v27/README.md). Full fresh
native Flat/VSA/BPE, pinned public GPT2 assets only; 65/65 oracle
ID/roundtrip observations, 287 registered candidate IDs, 40 actual
teacher positions/120 ticks, 90 free rollouts/819 ticks, zero
eventless. Old-fit 7/10, new-only old0/10 new7/10, cumulative
old2/10 new3/10, protected policy old7/10 new0/10. Real BPE
restricted fixture transfer gate negative. No G3, pretrained weights
or output substitution. Two focused guard tests.

## Deep Research V.28 — gradient-scored whole-sequence rehearsal

[Report](../reports/research/gradient_rehearsal_v28/README.md).
Google Sleep (June/October 2026) motivated a detached local
centered-gradient selector, not actual SWR/LLM distillation. Three
native owners, 540 actual acquisition ticks, 270 free rollouts/
2934 ticks. Matched 4 whole-case fit versus full 6; all pool and
reference acquisition charged. Random0 old17/18 new18/18,
norm/alignment/diverse old17/18 new17/18, full old17/18 new18/18.
No empirical priority promotion; actual public BPE harder test
next. Two focused tests. Combined **140 research tests passed**.

## Deep Research V.29 — actual BPE paired role transfer

[Report](../reports/research/public_roles_v29/README.md). Two full native
public BPE owners, 74 oracle codec matches, 352 teacher acquisition
ticks (192 teacher +160 exploratory), 128 independently executed free
acquisition ticks, 208 heldout free rollouts/2207 ticks. 16/32 new
labels actually prefix-matched, no fabricated EOS; 16 common feature
tensors equal on research receiver, not cross-path state reuse.
104 switched same-BPE-bag pairs, zero both exact; 103 invariant first
decisions. Both protected solves explicitly abstained. Harder real BPE
negative; input role binding remains needed. Three focused tests.

## Deep Research V.30 — equal-state recurrent LIF topology

[Report](../reports/research/lif_memory_v30/README.md). Six new owners,
20,964 actual hippocampal ticks, 480 heldout rows. First delay128
native31/60 vs anti50/60, strong LIF45/60 but poor recall MSE
.04572, 285664 silent-input spikes. Fresh input-gate panel strong
43→33/60, silent spikes305570→12439; native30, anti45. No promotion:
stability/accuracy tradeoff, fixed detached comparator not trained
paper model or native physiology. Six focused tests.

## Deep Research V.31 — actual main SWR writer requalification

[Report](../reports/research/main_sleep_v31/README.md). Detached main
5efa67e, 300 direct native windows/1200 episode attempts, current
gate 23/0 vs all23/217 current/stale writes; seeded222/0 vs matched
seeded207/15. Current top-1 25/35 vs matched24/35; no large
matched-dose superiority. Stock vote ancestry preserved. 7 focused
tests, no native source changes, no physical sleep ticks fabricated.

## Deep Research V.32 — same-window one-write priority

[Report](../reports/research/main_sleep_priority_v32/README.md).
600 real direct native windows including preview/rollback, 2400
episode attempts, 1020 discarded preview plus300 current final
actual writes. Matched window exactly, deficit and balanced
20/35 vs random13/35 twice, TD7/35. Mean margin similar; diversity
30 vs random21/23. Measurement cache mutation detected and rolled
back fully; costly preview prevents production promotion. Five
focused tests, main native source unchanged. No G3 or language.

## Deep Research V.33 — actual public BPE anchor dead-path test

[Report](../reports/research/anchor_focus_v33/README.md). Two full
native owners, 32 actual full-prompt transmits each arm, focus/sham
all applied but 16/16 teacher feature hashes exact to native.
All arms2/16 free exact, 0/8 both-order pairs, same actual costs.
Pre-transmit full-prompt seam plausibly bypassed by CA3 clause pole
recomputation. No promotion or role improvement. Two focused tests.

## Deep Research V.34 — exact detached SWR selection receipt

[Report](../reports/research/main_sleep_preview_v34/README.md).
Pinned main actual native preparation/window + copied local RNG.
300/300 same chosen IDs, full native actual receipts and margins,
scores CSV bit identical to V32; 300 actual windows/1200 attempts/
300 writer calls vs V32's 600/2400/1320 incl discarded previews.
600 read-only plan/rederive evaluations; 72 additional fresh native
REM-aged/interleaved direct windows, 23 high-error reverse, exact
selection/RNG/direction/TD. Three focused tests, no native main
source edits, no default activation or physical tick skip.

## Deep Research V.35 — reserve-calibrated algebraic successor

[Report](../reports/research/calibrated_successor_v35/README.md).
10 fresh owners,1320 native episodes,400 fit/200 reserve actual
edges,60 heldout. Noisy-fit clean reserve strict0/12→calibrated12/12
exact/verified; noisy reserve still abstains; reserve shift strict12
wrong proposals→0, majority abstain. No false native confirmation,
explicit paid reserve; six focused tests. No production activation.

## Deep Research V.36 — actual ordered public BPE pole comparator

[Report](../reports/research/ordered_public_pole_v36/README.md).
Native vs existing consistent and angle modes, 2 full native owners,
48 free rollouts/969 total acquisition+free ticks. Both ordered arms
actual query and event features change; exact 1/16→5/16 both,
EOS 2→13/14; no both-order role success, no consistent-specific
advantage. No default activation.

## Deep Research V.37 — native idle FP32 component bound

[Report](../reports/research/idle_roundoff_v37/README.md). 90 actual
matched synapse clone pairs with 3078 unit local idle ticks,
450/450 scalar roundoff bounds passed; native full owner parity
only24/90 (1-tick and floor split2), next spikes90/90.
Max post-teaching weight difference1.55e-6; HetSyn trace1.79e-6.
Existing advance_idle not changed; no exact durable state or
physical organism skip claim. Two focused tests.

## Deep Research V.38 — actual native selected pole focus

[Report](../reports/research/pole_anchor_focus_v38/README.md).
V33 dead path fixed at authentic selected single native pole,
same 2 seeds. 32/32 actual prepared queries changed and16/16
teacher feature hashes changed, native baseline independently exact.
48 free rollouts/948 native total ticks. Native2/16→focus8/16,
same-angle sham11/16, both pairs 0/8 focus and3/8 sham. No
semantic anchor superiority; 4 focused tests, no release.

## Deep Research V.39 — real SHD public event-data pilot

[Report](../reports/research/shd_native_memory_v39/README.md).
Official CC BY 4.0 SHD, verified archive/HDF5 hashes, two disjoint
stratified subsets with unseen test speakers. 3,281,069 input spike
events, zero cropped,50,400 native resampled EC-bin local ticks,
280 train/140 test samples. Native Laplace22/60 then36/80,
anti26/60 then41/80, time histogram35/60 then40/80. Real external
dataset, not full benchmark/learned native classifier; fixed
feature/readout comparator, no GPU/G3. Three focused tests.
