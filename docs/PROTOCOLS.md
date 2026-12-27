# Единые протоколы экспериментов, данных и проверки Flat / Lane1

Активный организм — Flat. Документы и код отдельной лаборатории перенесены в [архив](archive/connectome/README.md); его результаты не являются результатами Flat.

## Данные и оценка

- Фиксировать точный нативный словарь, SHA-256 токенизатора, dataset manifest, происхождение, права и сплиты обучающих, development и untouched reserve семейств. Не использовать reserve для выбора гиперпараметров и replay.
- Отдельно оценивать raw NLL/top-1/rank содержательных токенов, EOS на continue/stop, фактическое число событий, покрытие физических зон и дословную свободную генерацию. Не подменять отсутствие наблюдения нулевым спайком.
- Доказательство полезного поведения требует независимых ответов без скрытых исправлений декодирования, сохранения старого знания и нативной пластичности. Отрицательные результаты публиковать вместе с положительными.
- Трассы и candidate привязывать к точному получателю: runtime, seed, clock, topology, binding, payload hash, learning rule и live refinement mode. При несовпадении правил — chemistry_gain_only; без явного допуска нет live release.
- Снимки следует загружать только безопасным способом; мастер и пользовательские данные не перезаписывать.
- Идентичность новой записи TRACE-FIRST (`record_key_policy` v2) учитывает
  точные ID нативного входа; нормализованный текст остаётся признаком
  группировки семейств, не заменяет нативный вход. Старые бесколлизионные
  v1-корпуса читаются без изменения закреплённых SHA; при коллизиях нужно
  пересобрать новый корпус и привязанные к его ключам калибровочные данные.
- Захват `native_teacher_forced_likelihood.v1` не подтверждает равенство
  траекторий свободной генерации: исторический протокол оставлен неизменным,
  а ограничения и требуемый эксперимент закреплены
  [в диагностическом протоколе Wave29](archive/WAVE29_NATIVE_CAPTURE_PROTOCOL_LIMITS.md).


## Внешнее обучение и приём знаний: три независимых критерия

Слот — единица переносимого долговременного знания, а не произвольный снимок
живого состояния. Паритет вычислений при одинаковых весах и состоянии не
доказывает паритет разных правил обучения или устойчивость при изменяющейся
физиологии. Для каждой методологии следует измерять отдельно:

1. **Совместимость координат.** Форма тензора недостаточна: проверить словарь,
   сенсорный VSA-базис, адреса разреженных рёбер Mesh, порядок зон, параметры
   динамики и правила пластичности. `ziwago.organism.slot_binding` предоставляет
   недеструктивный аудит известных координатных зависимостей (а также отдельно
   изменяемого состояния маршрутизатора). Неизвестная зависимость не считается
   проверенной. Сам аудит не заменяет проверку живого пути.
2. **Притирка.** `x=0` означает, что первый и последующие контрольные тики
   прошли заранее фиксированные критерии без обучающих обновлений при импорте.
   Число предъявлений не равно числу физических тиков. Если критерий не
   достигнут в пределах бюджета, `x` неизвестен (цензурирован), а не равен нулю.
   Разделять холодный старт, сброс между предъявлениями, сохранённую траекторию,
   фиксированную химию и эволюционирующую физиологию. Отдельно измерять каждую
   зону, включая нулевые спайки в маршрутизированной зоне, и покрытие зон.
3. **Удержание и продолжение жизни.** Проверять новые эпизоды на живом
   локальном пути, замеряя старые независимые пробы до и после. Сохранение
   тензоров и качество на обучавших примерах не заменяют эти измерения.

Цена: `T_total = T_capture + T_fit + T_calibration + T_import + T_settle`;
`T_settle` — измеренное время физических тиков, а `x × cost/tick` — оценка
только при явно измеренной скорости. При сравнении разных устройств отдельно
фиксировать устройство, точность, число событий и знаменатель. Ускорение
одной фазы не выдавать за ускорение всего организма.

Для нативного Flat SLL существует самостоятельный кандидат внешнего обучения
`tools/benchmark_external_readout.py`: векторизированный mean-CE на **реально
захваченных** признаках, фиксированный словарь, без записи в живую сеть.
`readout_mean_cross_entropy_v1` отличается от последовательного локального
обновления и требует `chemistry_gain_only` при притирке. Его синтетический
benchmark измеряет только fit готовых признаков, не общую эффективность.

### External trainer wave 2 — fixed-organism module fitting

A seed identifies the recipient's construction/state, not a requirement for
cross-seed generalization. For deployment, pin the actual paused recipient
snapshot (clock, RNG, coordinates, parameters and module layout); a legacy
slot-only bundle cannot reconstruct missing transient state exactly.

Three separate optimization scopes must not be conflated:

* **Readout:** SGD, anchored dual/primal ridge, projected Adam with optional
  native-source-logit distillation. All consume the identical frozen
  spike-feature capture, fit train only, maintain the native token mapping and
  column norm, and report heldout separately. The selected exported method is
  declared before heldout scoring; no heldout search.
* **Mesh:** masked, batched truncated/full recurrent BPTT through the native
  max-winner/sparse recurrence. Fixed targets and recurrent topology, native
  winner/source identity and numerical tolerance are verified separately.
  The candidate installer checks original receiver, preserves owner and
  temporal/eligibility state, and transfers only native connection weights.
  Such a Mesh-level next-tick check is not a full-organism assimilation claim.
* **External replay:** optional version/identity-pinned rollback-image cache
  eliminates rewriting unchanged large tensors on each read-only capture.
  Small/volatile states and RNG are still freshly captured and restored for
  every case; the existing mutation guard remains active. Never reuse this
  cache across organism instances or concurrent/overlapping contexts.

Run `tools/benchmark_readout_methods.py` and
`tools/experiment_mesh_bptt.py` to reproduce controlled native experiments.
Report baseline and candidate quality, sample counts, cold/warm wall time,
full capture cost, and physical ticks separately. A bigger corpus, all-zone
corridor coverage, original retained knowledge/counterfactuals, and native
continued learning after bounded refinement are distinct acceptance gates.

Background methodology: [SLTT](https://arxiv.org/abs/2302.14311) and
[OTTT](https://arxiv.org/abs/2210.04195) are future memory-efficient credit
alternatives to compare, not implemented methods or validated speedups here.
[PyTorch AMP guide](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)
describes mixed precision hardware acceleration; enable reduced precision in
external optimizer kernels only after native float32 replay parity passes.

The staged exact-organism handoff (`ziwago.organism.trainer_handoff`)
pins the complete supported runtime snapshot, a disjoint case manifest and a
predeclared refinement/stability budget. A rejected candidate is rolled back;
there is no automatic commit into an actual living original. The accepted
trial must independently measure target acquisition, old knowledge retention,
physical-clock and all-zone evidence; no (x) is established otherwise.

Cortical pathway fitting (`tools/benchmark_external_drive.py`) uses native
GenesisSynapse conductance under frozen captured STP/fast-weight/gating
conditions. Every zone and FF/FB/REC path gets independent data; anatomy and
protected connections are projected at export. This is local teacher
conductance distillation, not full cortical BPTT. CA3's
`tools/experiment_ca3_batch.py` compiles collision-free associative appends
and validates native recall; preserves origin, episode traces and links.
Legacy private CA3 packages omit trace/link fields, so a CA3 candidate is
staged-only until the full atomic memory contract supports them.

### Full Flat external training — reduced-order proposal (Wave 4)

The archived experimental Connectome is not a replacement for the existing
16×1024 Flat organism. The training graph includes all cortical zones and
the actual FF/FB/REC slow matrices, the inter-column sparse anatomical
connector, Mesh's zone/recurrent edge weights, and the 516-dimensional native
SLL projector. It must not call native physical ticks or chemistry on every
corpus token. The live organism is the independent judge, not the trainer.

- **Fast group coordinates**: fixed modulo partition and group-average
  restriction with piecewise-constant prolongation. Reduced conductance
  R W P is exact for group-constant inputs; learned bounded group deltas
  lift into *existing* mutable native slow synapses. Per-edge bound slack
  and at most 10% relative row movement preserve masks, sign, pins and
  geometry. Native router and all block connectors remain in the reduced
  graph. Token-state activity is an approximation, not physical spikes.
- **Reduced Mesh/SLL**: group-summed existing sparse edges, max competition,
  group-level causal recurrence and native E/T projection. Pooling before
  winners is approximate; a single aggregate rate repeated in 4 coordinates
  is explicitly not 4 physical ticks. No learned auxiliary decoder path.
- **Higher-fidelity alignment**: actual cortical model's frozen operating
  point, native recurrent connectors, delayed LagPLV/AST and dwell locks can
  be used as an external differentiable reference. On two true 16×1024
  textual heldout prefixes post-prefill, route 100% and spike Jaccard
  0.938/0.894; not full teacher-free parity. CPU 8-lane throughput measured
  2.43× vs serial native inference on that comparison, not training speed.
- **Bulk corpus**: original GPT2 50,257 IDs, document-disjoint token windows,
  exact full-vocabulary softmax or bounded chunked recomputation. Low-rank
  changes can be materialized into the original 516×50,257 matrix; no
  persistent adapter or new inference head. Train-only scaling is not a
  change of native inference logits.
- **Handoff**: explicit original-token vocabulary growth before snapshot,
  exact original fingerprint, all cortical/mesh/SLL slots atomically
  staged and restored despite exceptions. CA3 and chemistry remain present
  in the original runtime, but their independent learned state is not
  fabricated by the reduced training graph.

Do not assume good surrogate CE implies useful native language generation.
Calibrate on sparse real observations and score fresh, disjoint
teacher-forced continuation plus raw autoregressive native output. Report
attempted vs accepted training positions, clocks, NLL, coverage and heldout
results independently. A large available corpus is not an assertion that all
of it has been trained. Never mark a proposal accepted merely because its
weights fit native geometry. G3, x and retention require additional native
acceptance measurements.

#### Wave 5: reusable trainer and matched native attribution

`ziwago.cortex.full_flat_trainer.fit_full_flat(core, corpus, config=..., device=...)`
accepts an exact initialized, exclusively paused Flat with all original token
IDs already registered and a verified document corpus. No external service
or private checkpoint is embedded; it is an API rather than a reconstruction
from seed. It returns the source export, staged-only candidate and report.
Dense AMP and exact chunked FP32 full-vocabulary CE are selectable;
performance must be profiled, not inferred. Optional native calibration
identifies the exact source digest and fit-corpus token digest and uses only
pre-captured afferents, decoder features and cortical rates. Caller is
responsible for train-only provenance. The final budget is exact; eventless
batches and skipped optimizer updates are not counted as learning. Accepted
batch positions and accepted eventful positions are reported separately.
A changed slot digest is not a language-quality result; record actual
parameter changes and independent native probes.

`make_native_ablation` and `run_native_ablation` package matched no-op,
decoder-only, Cortex+Mesh-only and full joint-candidate arms under the
original fingerprint and transaction. Fixed test cases and decoding are
caller-owned; RNG is reset to the same starting state in every arm. All arms
roll back and none is accepted for production. A full-versus-decoder
difference is evidence about attribution under this evaluation, not proof
of a standalone training method, lifelong learning or settling x.

Command line: supply your own explicitly authorized local receiver factory
that returns the original paused Flat (not a lab model), plus its exact
runtime digest and a prepared corpus directory:

```bash
python tools/train_full_flat_external.py --receiver-factory my_receiver:load_paused \
  --receiver-sha256 <exact-runtime-digest> --corpus ./corpus --out ./candidate \
  --device cuda --backend dense_amp
```

The output includes the detached source export and NOT_ACCEPTED bundle;
keep them private. This entry point does not automatically initialize
missing vocabulary, load secrets, download data or deploy the result.

### Wave 6 — research-driven external recurrent training, 2026-12-25

The full Flat's nonlinear recurrence and anatomical ownership must survive.
We studied the following primary sources, distinguishing applicable
techniques from research candidates. No other network is substituted.

| Primary source | Decision for Lane 1 |
|---|---|
| [FlashRNN, ICLR 2025](https://arxiv.org/abs/2412.07752) and [authors' kernels](https://github.com/NX-AI/flashrnn) | Batch the input projection, reduce repeated recurrent kernels; do not copy LSTM/sLSTM gates or assume the SM80+ fused backend runs on Turing. |
| [NVIDIA Turing tuning guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html) and [Ampere guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/) | T4 supports FP16 Tensor Core operations, but not Ampere TF32/BF16 capabilities. Profile both the recurrent GEMMs and vocabulary loss. |
| [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda) | Consider CUDA graphs after fixed-shape and static-control tests. Current masks/host conditions prevent a blanket graph-capture claim. |
| [PyTorch activation checkpoint API](https://docs.pytorch.org/docs/stable/checkpoint.html) | Non-reentrant recomputation of deterministic external recurrence trades extra compute for lower activation retention; exact forward/backward equivalence must be measured. |
| [Adaptive TBPTT, Aicher et al., UAI 2020](https://proceedings.mlr.press/v115/aicher20a.html) | Truncation introduces gradient bias; document-local scored windows can have a causal replay prefix, preserving additional recurrent history without counting prefix targets twice. |
| [Auxiliary objectives in RNNs, Trinh et al., ICML 2018](https://proceedings.mlr.press/v80/trinh18a.html) | Consider native-state auxiliary targets to preserve temporal representations; no persistent auxiliary inference head. |
| [Surrogate Module Learning, Deng et al., ICML 2023](https://proceedings.mlr.press/v202/deng23d.html) | Improve teacher alignment, especially rarely active native zones. Record coverage instead of declaring unobserved zones calibrated. |
| [E-prop, Bellec et al., Nature Communications 2020](https://www.nature.com/articles/s41467-020-17236-y) | Eligibility-based learning is a valid future external or local-learning experiment; the original rule contract still applies, and no new rule is silently activated. |
| [EventProp, Wunderlich and Pehle 2021](https://www.nature.com/articles/s41598-021-91786-z) and [forward spike-time gradients, AISTATS 2023](https://proceedings.mlr.press/v206/lee23b.html) | Event-time gradients are attractive for selected continuous-time spike models, but the arbitrary Flat chemistry/dendrite dynamics are not those equations. Do not claim exact Flat parity from these papers. |
| [GaLore 2024](https://arxiv.org/abs/2403.03507) | A later optimizer-state memory candidate; first measure the full-vocabulary projector and recurrent activations. Low-rank training must materialize into native tensors (no adapter at inference). |
| [Synaptic Intelligence, ICML 2017](https://proceedings.mlr.press/v70/zenke17a.html) and [EWC, PNAS 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101/) | Importance-weighted preservation needs genuine old-knowledge evidence; do not invent importance coefficients or protective pins. Compare paired old-task retention before deployment. |

**Implemented, opt-in.**

1. `--recurrent-backend composed` on the reduced cortex: for group activity
   a, recurrent path R, feedback F and fixed connector C, assemble
   K = 0.5 blockdiag(R) + 0.25 blockdiag(F) C once per forward; per token
   compute Ka. Gradients propagate through the composition to the same
   native lifting parameters. All nonlinear gating, state and causal order
   remain. Floating-point reassociation is not bit-exact and CUDA AMP is
   not yet validated, so the factorized default is unchanged.
2. `--context-tokens N`: each scored document window includes up to N
   preceding tokens from the same document. Separate valid-input and
   scored-target masks prevent double-counting or crossing boundaries.
   BPTT follows the prefix graph; it is finite replay context, not a
   continuous hidden-state cache or a proof of long-term memory.
3. `--recompute-recurrence`: non-reentrant exact replay of deterministic
   external Cortex/Mesh features during backward. No native tick, RNG
   draw, mutable runtime state, or extra persistent layer. Memory/speed
   trade-off must be profiled; default off.
4. `--alignment-mode balanced_zone`: compare actual pre-captured rates
   per zone separately for observed activity and silence. Average the
   available class means per zone, then average zones. Rare activity is
   not swamped by thousands of silent samples, and silent regions still
   exert a loss. The report lists active steps per zone; no observation
   implies no claim of calibration or warmup corridor. Default uniform.

Suggested next factorial trial on the **same exact receiver** after the
current private run: factorized vs composed under FP32 and FP16, 0/32/64
prefix, recomputation off/on with matched actual scored positions and
seed, identical heldout documents. Profile setup, data I/O, recurrent
forward/backward, SLL CE and export separately; choose hardware backend
based on actual elapsed time and peak allocated/reserved memory.
Native paired heldout NLL, raw free generation, slot ablation, old-task
retention, all-zone corridor through bounded settling and online
refinement remain the release gates. Never mark `x=0` from reduced maths.

### TRACE-FIRST 2.0 — opt-in external research compiler (Wave 8)

**Do not run a mass corpus fit just to check the pipeline.** The current
production runtime and all existing trainer defaults are unchanged. New
entry points are experimental; a solver produces `NOT_ACCEPTED`, not a
verified knowledge implant. The following order is intentional:

1. Prepare a version-pinned local event/role corpus with
   `tools/prepare_trace_corpus.py --input events.jsonl --vocab vocab.json
   --merges merges.txt --tokenizer-sha256 <native digest> --out <new corpus>`.
   Role spans must be tied to source characters, not labels. Explicit unknown
   or unsupported roles may participate in ordinary response CE but may not
   be silently relabeled. Preserve source, license, confidence, family and
   scene ID; declarations are not license clearance. Family components,
   exact normalized duplicates, and complete graph identities are connected
   before train/dev/reserve split and sharding. Optional capped near-duplicate
   lexical checks are not a semantic-dedup proof. `.jsonl` shards and manifest
   digest are verified on load. `--synthetic-scenes` creates graph fixtures,
   **not** a production training corpus or benchmark. The deterministic
   `select_curriculum` chooses train-only examples by information gain/cost,
   coverage and budget; per-family and group caps. It updates leverage via
   Sherman–Morrison; a greedy infeasible outcome is not a global proof.
2. Load the actually intended paused initialized Flat through a user-owned
   receiver factory. Explicitly register its existing complete original
   tokenizer vocabulary *before* anchor save. Use `save_trace_anchor` to save
   the private full runtime state and strict checksum/receipt. Preflight
   actually restores on the already-matching paused recipient and rolls back,
   verifying runtime/other-state/source/vocab/role/device identity. It will
   not silently reconstruct or replace a seed. State includes RNG and
   temporal/physiological history. Keep the private checkpoint separate from
   shareable package/source; no public upload. Do not apply a Wave-4 candidate
   to a new source digest or a recreated anchor.
3. F0 `ziwago.cortex.trace_frozen_replay.fit_frozen_replay`: fixed genuine
   caller-captured pre-role 516D features, physical pooled Mesh bins,
   chronological winning and grounded event evidence, separately captured
   post-role features, target token and family/position ID. Exact role gate
   replay and readout only; no invented event, no target passed to feature
   geometry. Validate post-role parity and anchor/capture SHA before fit;
   no training on dev, no families crossing splits. The supplied capture
   still requires independent causal/provenance validation. The separate
   `trace_capture.capture_native_observations(loop)` context copies genuine
   pre/post role features, final Mesh winner/grounding, bins and physical
   ticks from the normal native 516D path, only while learning is disabled.
   Use on an exclusive disposable evaluation/rollback branch; the context
   restores temporary instance hooks and poisons partial/failed captures.
   `observations_to_frozen_replay` attaches independent case/family/target
   metadata after the observations. No extra inference head or mutation to
   native source. No change to other slots.
4. F1 `ziwago.cortex.trace_first_trainer.fit_trace_first`: causal windows,
   valid and scored answer/EOS masks, optional full-prefix trace supplied
   from verified input scene spans at query onset only (replayed unscored
   in later windows). Explicit `annotated_input` is an annotation-assisted
   oracle arm, **not** autonomous role recognition. Compare a separate
   raw-text-only dev control on identical deterministic capped positions.
   In grouped `ReducedMeshReadout` single token bins are **approximate**
   and not physical dwell bins. The optional batched role gate scales
   [0:128], binds [128:384] using post-Mesh support and carries the attenuated
   history into the next token. No role input causes no behavior change to
   the old trainer. `scope=decoder_only` freezes Cortex/Mesh; `full` learns
   detached existing native paths. Decoder tangent SGD + retraction preserves
   unit/zero columns; outer raw+scaled dual CE uses full vocabulary with
   a separate constant raw foil margin; a foil is supervision, not a
   decoding mask. Hard-negative token margin uses the first shared-prefix
   divergence, no claim of full-sequence contrast parity. Raw CE rank,
   margins, scaled CE, norm-dependent lower bound, eventful counts, time,
   and source integrity are logged separately. Non-event rows count in
   evaluation, never as correct. Use optional anchor-pinned `calibration`
   with train record keys, native afferents, read features and zone rates
   to balance active/silent calibration; missing zone coverage is visible.
5. Optional CCL `compatibility_lift.lift_native_weights`: weighted Dykstra
   projection of mutable native matrix deltas onto the measured effective
   coarse target, selected old linear responses, hard box constraints. CCL
   in the F1 entry point validates nonempty/nonvacuous directions, source
   SHA, FP32 owner, immutable bytes, and exact materialized feasibility to
   declared tolerance. It checks FF compatibility before iteration and
   rejects conflicts/nonconvergence/cast violations, no clipping after
   solve. This constrains selected frozen responses, not whole-organism
   retention; current integration covers explicitly requested cortical paths,
   not all memory slots. The post-fit external metric is measured before
   lifting and never represented as a native score.
6. F3 `trace_acceptance.run_trace_attribution`: run real transactional
   no-op / decoder / Cortex+Mesh / full arms at the same actual anchor and
   matched case IDs, recording raw native outputs, clocks and zone corridor.
   Compare matched low-fidelity loss only with equal denominator and
   meaningful predicted gain. A low fidelity ratio asks for smaller radius
   or recapture; it is not acceptance. Censored or unobserved zones cannot
   be graded as x=0; a positive coarse endpoint can only bracket x. Native
   old-knowledge retention and new learning after release are independent.
   The evaluator ALWAYS sets `release_permitted=False` until a separate live
   retention study. F2 adaptive subspace/closure and HYPR/e-prop solvers
   remain proposed research, not implemented in this wave.

CLI (default preflight only, no GPU, no fit):

```bash
python tools/train_trace_first.py --receiver-factory my_local_loader:paused \
  --receiver-sha256 <exact runtime digest> --corpus <private corpus> \
  --corpus-sha256 <records digest> --out <new private directory>
```

Only after deciding resource and quality budgets add `--run-fit`,
`--device cpu|cuda`, `--positions`, `--seconds`, `--dev-positions`,
`--scope full|decoder_only` and optionally `--annotated-oracle-input`,
`--protection <private artifact>`, `--calibration <private artifact>`,
`--curriculum-json <train candidate/options>`; default fit budget 2048
positions / 120 s (time limit is between batches, not hard kill). Reserve
is never scored by the fit. Use the actual source for capture, and verify
its new anchor once before any large GPU job. External capture, teacher,
fit, import and settling costs must all enter time-to-quality. Ranges,
capabilities and licenses of real corpus sources must be checked before
assembling a training corpus. 2M → 10M → 30M → 100M proposed only after
separate native generation, paired role causality, old-retention and x
criteria justify each allocation. No automatic scale-up.


### Offline RF-NL joint margin feasibility witness (frozen features)

`tools/probes/sll_margin_certificate.py` is a read-only diagnostic, not a
trainer. Declare the native position, required canonical target, foil and raw
margin per constraint. For nonnegative coefficients `lambda` summing to one,
let `G` be the sum of the signed feature vectors grouped by their target/foil
columns (zero on frozen columns), and `d` the required minus current margins.
Every update satisfying all these inequalities must have `lambda @ d` no
larger than the support of the declared final-update set. Independent valid
upper bounds include:

- `rho * ||G||_F` for final (post-normalization) update radius `rho`;
- `cap * sum_j ||G_j|| - <G,W>` for mutable final column norm cap `cap`;
- `rho * ||G - Q Q^T G||_F + eps * ||Q^T G||_F` for additionally protected
  feature directions `Q` with `||Q^T Delta||_F <= eps` (orthonormal columns).

A positive gap above the FP64 numerical tolerance for any explicit `lambda`
provides a recheckable numerical infeasibility witness for the declared
constraints; the optimizer merely searches for a witness. `INCONCLUSIVE`
never certifies feasibility. Neither outcome proves useful native speech,
retention, or that Cortex/Mesh rather than a relaxed legal SLL budget must
change. The budget applies to final actual deltas, not optimizer step sizes.
The optional protection constraint is an explicit logit-response restriction,
not an empirical retention guarantee. A foil subset and canonical target
cannot cover all possible alternatives or full-vocabulary rankings.

`diagnose_native_capture` validates the capture digest, exact anchor and
position/token mapping, reports eventless constraints separately, and
computes in CPU FP64 on selected rows/columns only. It returns a coefficient
vector, raw gap, tolerance, separate support bounds, source hash and request
receipt; callers retain the native artifact and optional mask/basis for
independent rechecking. It performs zero physical ticks and cannot release
weights. The package runtime source is unchanged by this external tool.


### Offline RF-NL minimal intervention (paired with joint witness)

`tools/probes/sll_minimal_intervention.py` solves the minimum-Frobenius-delta
linear margin relaxation using the grouped constraint Gram and bounded
nonnegative dual coordinate ascent. For any nonnegative dual coefficients
`a`, weak duality yields a lower bound on squared optimal final delta norm:
`2 a^T d - ||G||_F^2`. For protected directions with permitted drift
`eps`, another valid lower bound is
`2 (a^T d - eps ||Q^T G||_F) - ||G - Q Q^T G||_F^2`.
The report applies a numerical guard and clips at zero. These bounds use
**the larger linear relaxation**, not a tangent-plane restriction; a tangent
restriction cannot establish global finite-step infeasibility.

The constructive search uses the native nonzero unit-column geometry. Write
`w = p + u`, where `p` is the fixed protected-basis component; retract only
within the free sphere of radius `sqrt(1 - ||p||^2)`. Native zero and frozen
columns remain byte-identical. All proposals are checked after source-dtype
rounding against the actual final delta radius, norm corridor, declared raw
margins and protected response drift. Verification uses FP64 arithmetic on
rounded weights, **not** native CUDA logits. No source mutation occurs. A
verified proposal supplies an upper bound and the numerical lower/upper gap;
this is not a global optimum claim on the nonconvex sphere. If no proposal is
found, the independent support witness can prove conditional incompatibility;
otherwise the result is inconclusive. The sphere search preserves the declared
basis even when positive allowed drift could make other solutions feasible.

`solve_native_capture_minimal` shares the existing exact-anchor capture
bridge, preserves the native projector dtype and maps compact column indices
to native token IDs. Missing eventful evidence suppresses constructive patch
output for the incomplete request. A returned patch is **not** a native slot
or accepted candidate; it is an isolated proposed array. Independent full
vocabulary ranking, native rollout, exact handoff, retention and continued
plasticity still gate any transfer. The runtime package is unchanged.


### Offline RF-NL active registered-vocabulary constraints

`tools/probes/sll_active_vocabulary.py` grows only violated target/foil pairs,
solves each subset from the exact original projector (never composes partial
patches), and checks all requested positions on every round. A frozen baseline
scan keeps the top K competitor scores and column indices for each row,
excluding that row's target. If a patch touches fewer than K columns, at least
one cached competitor survives; the strongest surviving one is the strongest
unchanged competitor over the entire registered vocabulary. Recompute scores
for the touched columns and the target, then take the maximum of the two
competitor sets. If the frontier contains the entire competitor set, it is
also valid when every column is touched. A strict size guard rejects any
other oversized patch. Ties use original registered-column order and no full
rank claim is made for failing positions. FP64 arithmetic is numerical, not
native CUDA logit equivalence.

The frontier is valid only for the same frozen source/features. Its build
requires one full streaming scan and it is not always faster for a short run.
A proposed complete solution is independently audited by a second streaming
full-vocabulary scan without using the cache. An intermediate failure grows
the constraint set or returns inconclusive without a patch. Numeric margin
buffers aid the search, but infeasibility must be checked on the **original**
required margins, never the stricter buffer. The subset lower bound is also
re-evaluated for the original margins. Final update radius, protected drift,
source dtype, zero/frozen columns and exact native token mapping remain checked.

`solve_native_full_vocabulary` consumes explicit (native position ID, positive
raw margin) requests from an exact capture; the target is the captured
canonical token. The shared anchor guard covers streamed tensor reads and
suppresses output when required events are absent. It distinguishes the
registered projector vocabulary from the complete tokenizer vocabulary.
No alternate-answer, native trajectory, independent generation, retention,
assimilation, or release claim follows from frozen full-vocabulary correctness.
Reproduce the CPU-only benchmark with
`python -m tools.probes.benchmark_sll_active_vocabulary` (one OpenBLAS thread
for the reported measurements). No runtime package or checkpoint is modified.

### Wave29 — strict staged retention/exposure options

Existing reintegration-plan.v1 and trace-acceptance-plan.v1 receipts remain
compatible. For new experiments, optionally pin `min_active_ticks_per_zone`
(integer or list in native zone order, each 1..stable_ticks) and
`min_baseline_retention_score` (strictly positive score floor, at most 1).
Both are included in the independent plan digest. Without a floor the old
pass criterion is retained for comparison, but eventless or score-zero
baseline cases are explicitly listed as `baseline_unproven_retention`; a
0→0 transition is not evidence that previously acquired knowledge survived.
`insufficient_exposure_zones` is distinct from `missing_zones`. A calibration
sample count does not establish physical exposure. TRACE-FIRST also retains
its independent rolling exposure policy. These gates are staged diagnostics,
not permission to release weights or declare live learning.

### Wave30 physical diagnostic boundary

The new [`physiology_equilibrium`](../tools/probes/physiology_equilibrium.py)
and [`criticality_ensemble_mr`](../tools/probes/criticality_ensemble_mr.py)
probes are offline engineering diagnostics. Held-load stationary equations and
controlled synthetic branching/feedback do not prove native closed-loop
stability, successful learning or phase calibration. Preserve the existing
native estimator, targets, physical clock and exact source/receiver gates.
For same-organism experiments, record actual effective load and local ATP/Ado,
global pressure, phase, gate reasons, physical events and real teaching/update
receipts; distinguish request-boundary admission from NREM physical ticks.
Local tick snapshot v2 includes full CPU RNG and conditional CUDA RNG; callback
side effects outside its roots are expressly not covered by local atomic tick.

### Wave31 modular research boundary

The offline [module response portfolio](archive/WAVE31_MODULE_RESPONSE_PORTFOLIO.md)
requires measured native responses and retention constraints to make a local
surrogate relevant; its synthetic feasibility and ideal parameter dimension
are not proof of actual functional rank or knowledge transfer. Preserve
protected weights and old vocabulary byte identities, including signed zero.
The [VSA audit](archive/WAVE31_VSA_IDENTITY_AND_REPRESENTATION_CEILINGS.md)
distinguishes official reference tokenizer identity coverage from actual
checkpoint coverage, and a forced fallback collision from live use. No
fallback-coordinate migration or new slot activation is authorized by these
diagnostics. SWR `learn=False` prohibits teaching writes but is not equivalent
to state-neutral evaluation; retain exact transactional observation.

### Wave32 engineering gates

[Integrated dispositions and independent evidence](archive/WAVE32_ENGINEERING_INTEGRATION.md).
The native quantile change is an exact arithmetic/work-reduction patch
with the old sampling policy, not a release of adaptive/stratified structural
plasticity. The offline active-rank sampler and mask-overlap metrics require
same-organism measurements before a new sampling policy can be considered.
The paired [single-contact study](archive/WAVE32_UPSTREAM_SYNAPTIC_IMPORTANCE.md)
is restricted to standalone, small CPU copies, no outstanding teaching
receipt, held cue/query and source/protected-weight fingerprints; absence of
a grounded cue event disqualifies retention even if the answer token matches.
Do not use it as automatic pruning authority.

The new H2S actuator is an explicit experimental configuration. Absent
in old/default runtime config means OFF; exact rollback and compatibility
restore cannot inherit an enabled flag. Sample t-1 H2S before any physical
mutation and preserve local zonal bounds; after chemistry ablation no
actuation. It must remain off for the original G3 protocol. Verify a new
source/state A–G preflight independently of CPU fixture success.

### Wave33 native and diagnostic boundaries

[Wave33 audit](archive/WAVE33_SWARM_AUDIT.md) separates deterministic
integrity repairs from proposed future physiology. A malformed address
or reward cannot publish a local replay/baseline receipt; deferred local
publication is not a general transaction over an external owner. Physical
load/continuation evidence requires valid chronological frames, actual
batch/zone geometry and finite measured values. Dormant zone protection
follows the same local gate as active zones. Exact snapshot verification
uses raw native bytes, with deliberate legacy singleton mean correction.

The language diagnostic uses actual observed decoder input after native
projection; reconstruction tolerance is not feature identity. Stable
centered EOS metrics and ideal convex-hull family margin are diagnosis,
not inference changes or actual all-vocabulary materialization proof.
No new physical diffusion, H2S activation, memory reindexing, or native
learning rule until source-pinned, seed-matched evidence is available.
Measure real free continuation, paired role families, all-zone corridors
and previously demonstrated retention after the new A–G preflight.

### Wave34 causal credit and delivery protocols

[Wave34 audit](archive/WAVE34_SWARM_AUDIT.md): snapshot rollback restores
both physical state and serialized counters/optional mask presence. Current
native replay admission cannot attach historical losses to newer mutable
column buffers; historical per-tick dendritic credit still needs explicit
versioned receipts before changing semantics. The action owner validates a
candidate before admitting its chemical RPE; failed reward admission leaves
the ticket and local weights untouched. No general atomicity claim for
arbitrary failing external owners. Source/clock/anatomy identities remain distinct.

The offline Mesh ledger distinguishes exposure, positive-edge reachability,
raw proposal, final fresh source, recurrent override and recurrence-only
persistence. Neither low delivery count nor high recurrence fraction is
proof of unnecessary wiring. Require matched-state paired interventions and
protected semantic/causal retention before altering topology. The residual
DHT address and nuisance-invariance probes are diagnostics, not activated
native retrieval or projector policies. New G3 A–G verification required.

### Wave35 physical credit and cost receipts

[Wave35 historical credit](archive/WAVE35_HISTORICAL_CREDIT_20261227.md):
local cortical feedback now resolves actual physical tick and a versioned
immutable exposure receipt (`branch-credit-v1`) for branch activity,
plateau and SST. Existing pre/post/gate evidence remains separate;
application-time chemistry policy unchanged. Missing/overwritten/idle
history must not masquerade as current state, and historic legacy
receivers without the branch data abstain. Full snapshot state includes
new metadata; compare new-source rollback on exact full bytes, not a
projection. Old/new ordinary-flow projection is a separate regression only.

[Metabolic ledger](archive/WAVE35_SPATIAL_METABOLIC_EVIDENCE.md) attributes
actual held-load model gross ATP use/replenishment to adjacent source
receipts, not net ATP difference, and requires constant-phase observed
before/after states. Do not equate delivered fresh destination counts with
semantic importance or physical electricity. Separate boundary truncation
of NO sources from decay, and test actual pairing of ATP/Ado. Replay
provenance under interleaved trajectories must be measured, not inferred
from storage order. No default chemical boundary, topological or replay
policy changes. New G3 A–G preflight after source revision, exact free
output and retention still required.

[Wave36 verified changes](archive/WAVE36_SWARM_AUDIT.md): tick restore must
preflight all owners and RNG receipts before mutation; unexpected application
failure latches fail-stop, including reward/credit/settlement. Default
historical credit v1 unchanged; optional bool plateau v2 versioned
explicitly. Prediction-to-credit guards bind scored evidence to its owner
until consumption, not arbitrary pre-score frame provenance. Keep native
synaptic credit accumulators in FP32 independently of external AMP.
For legal-sequence marginal training, independently capture every accepted
prefix at identical restored anchor; compare shared-prefix native rows,
include full vocabulary and EOS, and validate actual free generation.
No offline boundary, chronological replay, checkpoint planning or response
secant policy enabled. Re-run G3 A–G before claiming transfer.

[Wave37](archive/WAVE37_SWARM_AUDIT.md): current replay credit owns a
deep independent receipt; explicitly scored target/loss and source locator
must agree with current evidence. Invalid selected sleep input retains
queue record and fail-stop; atomic tick can restore the prior state.
Validate mutable phase and orchestration controls before their physical
owners advance. CPU external NumPy checkpoint writes must bump the owner
PyTorch version, and deferred PDSR metadata is part of protected rollback.
Native captured spike counts must be binary at each observed physical
cell and Mesh activity/source sentinel must agree. Legal sequence
marginal weights use stable trie posterior rather than rounded full-path
log scores; EOS margins are difference-first. Hindsight dwell frontier
must not be deployed as a causal policy or called content evidence.

[Wave38](archive/WAVE38_SWARM_AUDIT.md): sampled leaky action noise uses
the exact integrated endpoint variance; no continuous first-passage
or deterministic-draw equivalence for changed subdivision claimed.
Validate restored action owners/clock/ticket and stage thalamic candidate
states before publishing; the default silent/normal paths remain exact.
PV native batched credit uses mean of within-example products (not product
of means), B1 exact. Before-image disk rollback needs original-byte digest
verification, not just shape/size or equality to bytes reread. Native
SLL modulation must be admitted before consumption and physical credit.
F1 calibration uses observed post-axis read; strict legal prefix assembly
requires individually captured full native alternatives, eventful rows
and exact shared-prefix evidence. Sparse Mesh remains opt-in research.
Temporal Laplace readout is not a chronology certificate.

### CAM-Dynamics research branch — opt-in, exact-anchor evaluation

See [CAM-Dynamics research integration](archive/CAM_DYNAMICS_2026-12-27.md).
`python -m ziwago.research references` runs the bounded detached reference
portfolio. `python -m ziwago.research native` requires an explicitly disposable
same receiver, private exact anchor and independent capture/generation families.
Only fixed CAM cue gains and a bounded internal CA3 read index enter the native
comparison. They are scoped to one receiver and its read-only evaluation;
normal behavior and native clocks are unchanged. No target-conditioned gate
or logits injection. A matched initial anchor is not matched pretarget state.
No automatic native activation, weight install, retention certification, or
G3 acceptance. All other mechanisms return detached proposals/diagnostics.

### CAM Phase II — same-target-state capture and reserve-only calibration

[Phase II protocol and raw fixture evidence](archive/CAM_PHASE2_NATIVE_2026-12-27.md).
`python -m ziwago.research stepwise` performs exact nested restore of full
pretarget state for one source-gain-off comparison; actual registered full
vocabulary/event evidence and unscored attempts are explicit. `calibrate`
fits family-balanced train-only reliability; dev admission or fallback 1.
A separate same-anchor native comparison may use admitted gains only on
predeclared independent reserve families, during real read-only evaluation.
No target enters the cue hook. `--factorial-summary` checks four independent
BASE/CA3/cue/both policies and reports paired family effects, not retention.
The tiny CA3 and STP native probes are owner-level causal experiments, with
negative controls; no G3, live training or physiological release claim.

### CAM Phase VIII — frozen directional feasibility (small native fixture)

`python -m tools.probes.cam_native_phase8 --seeds 17 31 53 --out phase8.json`
captures actual decoder coordinates on independent STOP/GO reference-prefix
localizations in an exact, disposable receiver; verifies that
`decoder_input(last_features) @ w_projector` reproduces the full raw native
logit tensor exactly; and keeps eventless forks unavailable. Independent
unconstrained native free rollouts are separate evidence. All arms restore
the exact same anchor. `native`, sensory residual1 and equal-angle control
are preregistered; new prompt families never enter fit.

Let `d = x_stop - x_go`, `v = w_EOS - w_cont`. Both pairwise margins at least
`m` imply `d @ v >= 2m`. With fixed actual column norms, an upper bound is
`(||w_EOS||+||w_cont||)||d||`; with a final update `||Delta||_F <= rho`, the
stronger directional bound is `d @ v + sqrt(2) rho ||d||`. These are necessary,
not sufficient or full-vocabulary conditions. Unlike the RF-NL sphere
probe, online SLL SGD in this fixture uses rank-one additive updates without
unit retraction, so a unit-column corridor is not assumed. The detached
small dense linear solve uses all registered vocabulary foils on eventful
training pairs, an explicit final Frobenius radius and optionally the
orthonormal span of observed training-prefix features (bounded projected
drift). The original unbuffered constraints are used for independent
nonnegative support witnesses; a failed search without a positive witness
is inconclusive. Successful candidates are checked after source-dtype
rounding in FP64 on the full registered vocabulary, followed by untouched
dev/fresh fork rows without refitting. No weights are returned or installed;
no candidate affects the native generation used in this experiment. Dense
budget is at most 1,024 constraints and one million projector entries, not
a G3 large-vocabulary implementation.

### CAM Phase IX — matched native context training and rehearsal

The experimental `cam_train_transport.training_transport_trial` binds one
disposable training owner, exact source/state, ordered prompt inventory and
supervised wave manifest. It is inactive by default. It records the actual
raw stimulus, selected one-pole query, transmitted query, actual decoder
query and preparation clock. Native training and inference can use the same
bounded prompt-only tangent transform (Phase VII), without a target entering
the context hook. The training scope rejects evaluation, undeclared prompts,
unsupported multi-pole/ngram preparation and incomplete receipts. It does
not change native clocks, raw output logits or the native local learner;
the existing separate fork credit scope remains supervised-training-only.

`python -m tools.probes.cam_native_phase9 --seeds 17 31 53 --out phase9.json`
trains one common old anchor, then restores it for each arm. The new
curriculum counterbalances two cue word forms and positions within each
family. Native CE, native contrast, residual contrast and equal-angle
contrast use the identical new pair inventory and fixed physical schedule
from a native training pilot. A fifth residual rehearsal arm replaces four
second-form new fork pairs with four same-response-length old pairs at the
same positions/windows; this trades new-data exposure for rehearsal rather
than claiming free extra updates. Rebind the *same* schedule to its explicitly
different training manifest, and require identical actual physical prep and
token-frame tick IDs. Compare same-policy old free and conditional target
positions at baseline and after each treatment, including lost/gained
availability and correct margins at jointly eventful positions. Native
free outcomes are separate from physical reference-prefix localization.
Fresh marker combinations/prompt families are never trained or used to
select arms. Neither this guarded experiment nor its synthetic receipts
admit a real private checkpoint; no production activation or G3 claim.

### CAM Phase X — signed directional coherence and ordered preparation

`python -m tools.probes.cam_native_phase10 --seeds 17 31 53 --out phase10.json`
compares native, existing `consistent` ordered query preparation and existing
`angle_control` ordered **prep-only** rotation during matched native contrastive
training. The latter preserves the same ordered chosen answer query as the
consistent route for an identical starting state; it rotates only the
physical preparation at equal angle. This is different from the Phase VII
rotated sensory-tangent/decoder-query control. No default query mode changed.
The exact-owner training observer records actual preparation input and chosen
answer query and requires the actual supervised decoder query to match.
Ordered modes cannot be combined with the separate training tangent treatment.
The read-only native probe admits explicit ordered modes only with detailed
physical receipts and validates the returned query mode; default calls and
default receipt shape remain unchanged.

On complete conditional reference-prefix fork observations use actual
`d_i = x_stop - x_go` at each native stage. Average nonzero unit differences
within each training family, then average the family vectors equally.
Resultant length is directional consistency, not mutual information or
correctness. Fit a detached axis only on training, using leave-family-out for
every training form; fresh families never contribute. SVD of the family mean
matrix estimates the leading common subspace; orient its principal axis on
the training mean only when unique and sign identifiable. Sign-flip
enumeration across training family means is a descriptive directional control,
not a significance claim. Zero/missing differences have no invented cosine.
Store original pair differences, family-cosine matrix, coverage and heldout
projections for independent checking. Separately measure actual pairwise
`d_i·(w_EOS-w_cont)`, alignment with the real projection, both actual raw
full-vocabulary margins and free completion. No offline axis or classifier
is used by the native organism and no target enters query preparation.
Fresh prompt combinations are independent of prior phases; no G3 admission.

### CAM Phase XI — prospective shared-axis local projector credit

`python -m tools.probes.cam_native_phase11 --seeds 17 31 53 --out phase11.json`
calibrates a signed family-balanced axis and paired midpoints from actual
**training-only** conditional features at the common exact pretraining
receiver. The old protected basis is the SVD span of prior *training*
legal-position features, not old unseen or new fresh evaluation rows.
The attached scope admits only the latest physical eventful native
supervised fork receipt, and modifies only the local owned SGD projector
update. The actual forward, original CE/contrast error and native cortical
transpose remain intact. On matched STOP/GO training forks a bounded
heuristic term reinforces the shared sign on canonical EOS/continuation
columns, gated by the actual signed centered feature projection and actual
pair margin. No feature or axis is used at inference. Control arms use
capped native base, old-subspace projection only and equally normed
orthogonally rotated axis. Every arm is limited to the native per-step
SGD request norm and final displacement radius 2; protected arms also
require actual rounded `||Q^T Delta||_F <= 1e-5`. Backtrack or leave the
projector unchanged if rounded verification fails. Separate projector
applied-step counts from actual eventful SLL learning and other plasticity.
Matched prep/physical token clocks, read-only exact old baseline/after
retention and independent new/fresh free rollouts are mandatory. Frozen
subspace protection is not native old-trajectory retention or G3 admission.

### CAM Phase XII — protected mixed-pair midpoint balance

`python -m tools.probes.cam_native_phase12 --seeds 17 31 53 --out phase12.json`
extends the existing Phase XI native training-only projector scope. For
each observed eventful matched training fork, combine the live observed
read with the opposite real pretraining captured TRAIN read (mixed-time,
not simultaneous physical capture). The pair difference and midpoint
yield two separate quantities: separation s and offset h; weaker
canonical margin is s/2−|h|. A bounded local offset credit projects the
midpoint out of the protected old span and both frozen-reference and live
mixed contrast directions, reduces offset according to a tanh rule, and
by itself preserves those contrast projections. The same-norm orthogonal
rotated null also does not change the midpoint projection. Both use the
same scalar rule on their actual trajectories, include the existing
shared-axis credit in the combined arms, preserve the native forward and
ordinary local CE/cortex credit, and are inactive in inference. Cached
opposite coordinates, reference and mixed offset/separation, proposed
component and actual rounded combined effect are separately receipted.
The common per-step native norm cap, final displacement radius and
old-subspace bound remain enforced. The frozen-pair midpoint-only
support bound is conditional on preserving contrast, not a certificate
about evolving features. Four protected matched training arms and actual
old/fresh paired free/conditional checks; no retention or G3 admission
inferred from a midpoint request alone.

### CAM Phase XIII — protected two-row joint local auxiliary credit

`python -m tools.probes.cam_native_phase13 --seeds 17 31 53 --out phase13.json`
uses a real observed supervised fork and its opposite genuine cached
TRAIN feature (mixed-time), with the actual current W and hypothetical
unrounded projected native base SGD request. For signed rows A0=(x_s,-x_g),
A=A0P, target pair margin m, deficits b=m-A0 w_base, solve A z>=b in
the protected complement. The two-row Gram active-set enumeration
verifies numerical KKT for minimum auxiliary norm; bounded search
returns explicit feasible uniform-slack upper bound and independent
lower bound lambda·b-R||A^T lambda|| for a nonnegative simplex
lambda. Positive guarded lower bound certifies radius incompatibility,
not a failure of a heuristic search; rank ambiguous cases remain
inconclusive. Each receipt records two-row Gram, active coefficients,
support witness, numerical guards and slack limits for independent
arithmetic checking. Equal/opposite local column halves yield a
projector auxiliary norm ||z||/sqrt(2). A same-norm rotated null in the
protected complement of both constraints is the matched control.
The joint request is not a solution of the final rounded combined
step: native per-step cap/final ball/Q-drift clipping is applied to
the full base plus auxiliary request; verify actual canonical margins
and residual after the real rounded native update. Ordinary forward,
CE/contrast, cortex/Mesh learning and inference remain unchanged.
Prospective frozen per-pair diagnostic at radius 2 is optimistic
individual two-column geometry, not simultaneous pair/full-vocabulary
fit. Exact source/owner/train manifest, old positive-baseline
retention and independent free/fresh native evaluation; no G3 or
external install.
