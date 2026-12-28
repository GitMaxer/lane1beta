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

## Deep Research V — opt-in shadow reference suite

The experimental namespace is **ziwago/research/**; it is not an alternate
organism, answer path, checkpoint owner or live physiology. A reference return
value, even when admitted mathematically, never authorizes native promotion.

- A provenance fusion: cluster only attested common ancestors, require an
  independently calibrated residual covariance; missing ancestry abstains.
- B CA3: per-row nullspace-constrained replacement under native zero-diagonal
  and box invariants, plus a bounded soft alternative. Report unresolved rows,
  novelty, update norm, raw fit, protected spill, and before/candidate digests.
- C dual semantic/identity addressing and bitemporal metadata-only episode
  ledger. No answer value, no future-recorded episode, conflicts remain visible.
- D isolated receipt-based retractable ridge oracle; rebuilds C/M from active
  receipts deliberately (not yet an optimized Cholesky downdate). Row-wise
  constrained solve prevents silent diagonal zeroing after regression.
- E antisymmetric order sketch, F scope-checked budgeted replay proposal,
  G signed diffusive credit proposal, H bounded verification decision, J
  successor feature proposal: independent reference kernels, no physical ticks,
  ATP debits, receipt consumption in live owners or sleep writes.
- I quantized residual frontier: exact candidate rescoring in float64
  reference, compare against the native full score vector, no replacement.
  The float64 slack is not an FP32/CUDA certificate; full softmax, training,
  sampling and EOS policy are out of scope. Native exact score remains authority.

Use the explicit native adapters in ziwago/research/native.py. CA3 preview uses the existing owner's bipolarization and association
matrix without writing; SLL frontier uses the actual ordered vocabulary,
decoder_input and last eventful feature, and checks the existing native
score vector. Neither function changes RNG, features or weights. A caller
snapshot ID is an attestation, not itself proof of a checkpoint digest.

The existing same-target-step calibration probe accepts --research-shadow
to record the observed episodic ancestry and SLL frontier independently for
the all-source and ablation branches. Other ancestry paths are explicitly
unobserved, not assumed independent; no gate or logits change. Existing
family splits and shared-state contract remain mandatory.

Focused tests: python -m pytest -q tests/test_deep_research_v.py
tests/test_mesh_source_reliability_contract.py tests/test_coincidence_sll.py
tests/test_ca3_batch.py

Before promotion: exact source/checkpoint/capture binding, held-out family
separation, actual physical events and post-role features, native free
generation, retention/continued learning, no-op/rollback, matched budget,
and true wall/VRAM profiling. Never interpret a synthetic result as a
native G3 improvement.

### Deep Research V — native controlled arms and reproducibility

The stepwise probe can also accept --research-cue-controls, restoring exactly
the same pretarget snapshot for three extra conditions per source: sham
(identity), duplicate (two copies of the same contribution), and rotate
(a one-coordinate roll with unchanged mathematical L2 norm). These are
label-free controls only, not authentic independent/correct/wrong-role/
stale-version episode interventions. Zero and rotation-invariant sources
are reported as noninformative. Controls are rejected outside an existing
evaluation_context and never modify the post-Mesh scores directly. All-source
and ablation pair construction stays unchanged. CA3 retains its resonance
scaling; duplicate is intentionally a pre-Mesh dose perturbation.

The retractable ridge oracle now has an explicit data-only isolated state
format and bounded active/consumed receipt counts. Restoring rebuilds C/M,
validates the statistics digest and rejects duplicate/unknown receipts.
This is not a native checkpoint format or a security signature.

Independent reference run (different deterministic NumPy RNG from research
report; no model weights or corpus required):

    python tools/probes/deep_research_v_reference.py --output /tmp/reference-v.json --samples 5000 --queries 32

For cross-checkout default behavior, use the same probe script, passing the
baseline and branch checkouts separately, then compare output bytes:

    python tools/probes/deep_research_v_default_parity.py --checkout BASE --output /tmp/base.json
    python tools/probes/deep_research_v_default_parity.py --checkout BRANCH --output /tmp/branch.json

Five seeds, three positions each, tiny native test fixture. Cache pointer
and object-ID slots are normalized because they are process-local. Every
other serialized state leaf, native score, event total, L5, context and
token order goes into the receipt. This is not G3 parity or evidence of
new correct native speech.

Promotion remains blocked until real source/role/version intervention pairs,
independent family sets with genuine native free rollouts, exact checkpoint
binding, retention, continued learning and device profiling are collected.

### Native CA3 association-only negative-control probe

    python tools/probes/deep_research_v_ca3_native.py --output /tmp/native-ca3-v.json

Train a small real Hippocampus via ca3_store_pair and clone its owner. Change
only w_ca3_assoc in each cloned experimental arm; auto/sequence matrices,
theta state and cue identities remain fixed. This is neither the full native
append writer (which also changes auto/sequence state) nor a promotion path.
Score the actual iterative ca3_retrieve output against all stored bipolar
targets plus the corrected target; ties are not counted as correct. Test
both bipolar and binary query representations separately. The strict arm
abstains rather than clipping inadmissible proposals. Measure current,
stale, protected and margin separately. Raw linear invariance is not a
guarantee of recurrent recall or language retention.

Use the companion read-only native DG geometry probe:

    python tools/probes/deep_research_v_dg_geometry.py --output /tmp/dg-v.json

It uses actual encode_ec, dg_code(track_usage=False), sparse DG->CA3
projection, ReLU and native bipolarization. It measures unique input,
DG and informative CA3 addresses and pairwise cosine; the DG usage counter
is checked unchanged. Distinct content, semantic role, episode identity
or historical validity must not be inferred from geometry alone.

## Deep Research V.2 — version-attested native recall routing

An explicit evaluation-only version route is now supported by
DualHippocampus.language_evidence and Flat._language_token_distribution
(research_version_route). It is **not the default** and does not infer a fact
key, semantic scope, world time, acquired time, source precedence, or answer
from a question. The caller must attest these independently.

NativeVersionBinding captures a unique, resident native integer DHT ID,
complete four-modality address, exact episode + bound slot + role code digest,
and observed source SHA / trajectory / physical tick / step. Legacy decimal
aliases count as contested ownership but cannot qualify themselves. No raw
answer value is stored in the version manifest. A checked manifest is data
only, externally pinned by a digest, and still revalidated against live
ownership at query time; a self-reported digest is not a signature.

The route resolves the explicit bitemporal metadata and admits at most one
native already-recalled ID. It cannot inject a missing recall candidate,
derive a token from the ledger, increase the native score, displace the SLL
decoder, bypass CA3 pattern/query similarity or produce surface text. Absent,
contested, evicted, tampered, stale or not-recalled versions abstain. A full
Flat caller must enter evaluation_context first. Historical questions use
different explicit world / knowledge clocks, not the physical simulation tick.

The native version route reference also offers:
- bounded replay proposals only for a currently eligible, already-recalled
  native version with an exact owner-bound, separately calibrated utility
  and tick-cost receipt. Duplicate measurements and mixed query clocks
  reject. No SWR execution, ATP debit or owner state change.
- successor feature proposals only for exact observed adjacent source /
  trajectory steps with matching previous tick, scope and bitemporal clocks,
  not graph proximity or DHT collisions. No graph write.

### Partial measured cross-source ancestry

With research_trace_ancestry (explicit read-only evaluation) the native
Pool C vote path records only winning max-vote owner IDs per token (ties are
retained). TDR records actual surviving positive Pool C rank contributions;
pre-Mesh scoring records only selected finite nonzero vector contributors.
The intersection identifies partial common episodic/TDR provenance. Readout
and CA3 remain explicitly unobserved, and incomplete ancestry must not be
treated as independence or calibrated reliability. No cue weighting changes.

The existing stepwise probe's --research-shadow includes this observation.
Its --research-cue-controls adds a separate tdr_pool_c off arm: removes C
rank support while retaining the episodic route. This can change the TDR
shortlist and readout input candidates; it is not an isolated output-logit
intervention. Control arms do not inject correct/wrong-role answer vectors.

### Reproduce version fixture

    python tools/probes/deep_research_v_versioned_native.py --output /tmp/version-native.json

Five seeds, eight synthetic fact families, three distinct observed versions
per family with deliberately identical native DHT addresses within family.
Actual DHT/PPR verify and native CA3 predictions feed continuation votes.
A->B->A variants maintain separate episode IDs despite repeated fact token.
Compare the existing path and version filter on the same captured recall.
The semantic key, version relation and world/known time are oracle fixture
metadata, not learned recognition or proof of native free speech. No G3,
checkpoint, corpus or GPU measurements. Full release requires the same
causal/heldout and retention criteria as Deep Research V.

## Deep Research V.3 — measured shared-origin dose intervention

Partial common origin is now quantified conservatively. For each token
actually retained in the TDR contextual vector, take its observed positive
Pool-C rank contribution divided by the total contextual rank score, times
its retained pre-normalization softmax mixture weight. The lower bound
counts a token's contribution only if all its winning native episode
owners are present in the episodic cue; the upper bound counts any common
owner. Missing owner/score/weight evidence abstains. This is a partial
rank-support/mixture proxy, not a causal decomposition of the final unit
vector, calibrated probability or proof of factual reliability.

Explicit SharedCueControl admits two evaluation-only modes:
- factorial: (episodic gain, TDR gain) in {0,1}², applied to the already
  formed unit cues, not upstream ranking or readout candidate membership.
- overlap: episodic gain remains 1; TDR gain = 1 - lambda * measured lower
  shared rank mass, lambda in {0,0.5,1}. Unobserved or absent joint ancestry
  yields gain 1. No input label, gold answer, token-dependent logits or
  class-specific multiplier.

Scale *after* source normalization, otherwise nonzero gains cancel. Fixed
arms cannot be combined with the earlier duplicate/rotation controls.
Record effective pre-Mesh digest, physical event evidence, shared support,
source gains, actual native score outcomes and censored reasons. No live
activation or default weighting change.

Same-snapshot receiver adapter: ziwago/research/shared_probe.py
capture_native_shared_case requires an existing disposable evaluation
context, restores the exact supplied pretarget snapshot/RNG before each
of six arms, verifies frozen projector digest and stable pre-intervention
mass, never passes the supervision target to the forward, computes target
NLL / pessimistic tied rank only after the actual score, and restores the
pretarget snapshot on exit. This is not a loader, actual G3 capture
attestation, or a full runtime model fingerprint.

The existing stepwise microtraining probe now accepts
--research-shared-controls and exports explicitly typed same-target-step
shared_cue_cases. Analyse offline with:

    python tools/probes/evaluate_shared_cue_calibration.py --input REPORT.json --output FIT.json

Family split is disjoint; no selection on heldout rows. Case IDs, pretarget
receipt SHA, projector SHA, family split and outcome availability are
validated. Choose lambda on calibration-only family-balanced paired NLL
means; complete coverage and at least three families required. Optional
--selection-rule rank_guarded also requires calibration top-1 nondecrease
and non-worsening mean pessimistic rank before a nonzero gain can be chosen.
Do not choose this alternative using the same already-inspected heldout
families. The heldout evaluator vetoes worsening NLL or rank regardless
of fit criterion. Factorial NLL interaction L11-L10-L01+L00 measures
nonadditivity at the same observed state, not redundancy by itself.
Censored cases remain in denominators. Even component pass is not release.

Independent executable fixture:

    python tools/probes/deep_research_v_shared_cues.py --output /tmp/shared-nll.json
    python tools/probes/deep_research_v_shared_cues.py --seeds 47 48 49 50 51 --selection-rule rank_guarded --output /tmp/shared-rank.json

Each seed: six train, four calibration and four heldout families, two
observations per family. The existing LocalProjector consumes genuine
eventful native features only from train families. Its output weights
are then frozen. The calibration and heldout observations use correct or
misleading native episodic cues, with target withheld from the forward.
The final fixture queries use independently seeded latent class centroids
rather than the output-token embedding. The tiny 2x32 synthetic binary
fixture is deliberately not a language task or a G3 capture. Main remains
unchanged until actual independent free
generation, retention, continued learning and exact-anchor admission.

## Deep Research V.4 — production closed-loop and compact continual memory

The research native_continual module captures the actual production prefill
at the first _language_token_distribution call on one-beam free generation,
then restores that precise capture and performs training-only teacher forcing.
Each step records real contiguous physical frames and the feature coordinate
actually consumed by the native projector. The target is consumed only after
the forward. The training capture rejects holdout splits, absent or invalid
EOS, invalid score/event receipts and changed projector/coordinates. The
original owner, RNG and clock must roll back completely.

Independent evaluation uses the **existing strict native_generation_probe**
with production pure_neural_generate_response, one beam, raw argmax, no
recovery and no adaptation release. It compares exact selected token IDs
including natural learned EOS in addition to the native surface check. No
forced prefix, EOS, target, vocabulary mask or output repair is allowed; the
fixed max-token budget is not derived from the answer. Retention compares
the same disjoint heldout inventory; a zero baseline is explicitly
"no_baseline_competence", not 100% retention. New loss of any previously exact
completed sequence or incomplete new acquisition vetoes the isolated
component. No isolated pass can authorize G3 release.

Optional frozen V.3 CalibrationPolicy can be passed to the free evaluator
only after exact native projector binding and fit/heldout family and case
separation. It attaches the label-free pre-Mesh control to the actual native
decoder call inside read-only evaluation. The existing strict observer still
validates real scores, selected tokens, physical clocks and EOS, and the
temporary wrapper is removed. No native score changes outside the existing
controlled cue path.

### Compact local projector ledger

Persist the existing LocalProjector sufficient statistics rather than old
feature rows: Gram G (D x D, FP64), cross-product C restricted to active
token columns, counts, column indices, vocabulary/feature-coordinate
metadata and bounded consumed/active receipt identities. On resume,
reconstruct the exact dense native statistics and use the native solver.
Clean replay of the same captured rows is the equality oracle, not the
normal compact update path. An externally pinned typed digest, unique
case/prefill receipt, exact feature coordinates, active inventory,
capacity and finite/symmetric statistics are required.

Retraction requires the exact previously consumed training capture bytes
(authenticated by its stored digest), not just an old key, guessed target
or caller-supplied weight delta. The existing LocalProjector.retract is
applied to a detached statistics owner; a new observation can be appended
atomically. Missing/reused/altered receipts, asymmetric Gram, unsupported
nonzero cross columns and invalid arithmetic reject rather than repair.
A floating-point downdate is compared against a clean rebuild; do not
claim bit identity if only a numerical tolerance holds. No old rows are
stored in the compact ledger; an authorized source must supply a receipt
for removal.

The optional folded solver directly factors Gram + ridge*I and computes
mean(C) = sum(C_active)/V (FULL vocabulary size). Absent token columns
share one exact mathematical RHS (-mean); supported columns solve
C_active - mean in bounded blocks. It does not allocate a dense cross
matrix at this solve boundary. The expanded candidate still includes all
native vocabulary columns, including unobserved ones. Compare actual
native dtype weights against the dense reference; summation/block
arithmetic need not be bit identical. The advance/downdate path still
reconstructs dense temporary statistics and full W; no peak VRAM or
production latency improvement is claimed.

Reproduce:

    python tools/probes/deep_research_v_native_continual.py --output /tmp/native-continual-v4.json

Five seeds, six training and four heldout prompts per stage, three stages
of synthetic symbol sequences. Two real 128-cell cortical columns, exact
516D Coincidence SLL feature path, full 32-token fixture vocabulary and
natural EOS. TDR and episodic verbal evidence disabled to isolate SLL
projector retention, deterministic fixture VSA/tokenizer, forced-low
threshold fixture for event coverage. Teacher-forced training only,
independent untouched prompt families in actual production free evaluation.
Compare new-only statistics, incremental compact cumulative statistics
(bitwise checked against clean cumulative rebuild), and new-only fit with
the existing selective margin projection over old training references.
Common B training captures are taken on A; common C captures on the
pre-registered cumulative B, all arms consume identical feature receipts.
No body retraining, exact G3 checkpoint, production corpus, or speech
understanding claim. The correction fixture uses a real fresh teacher
trajectory for one changed sequence and tests the replacement statistics
against a clean rebuild; it is not a new heldout factual-correction claim.

## Deep Research V.5 — balanced novel-pair composition (diagnostic only)

Use `tools/probes/deep_research_v_composition.py`. This is a fixed synthetic
symbol transformation challenge on the same tiny, actual Flat 2 x 128
Coincidence SLL fixture as V.4, not natural language or G3. The 32-ID
stand-in inventory includes 11 cue IDs, 11 disjoint output IDs, two operator
IDs, seven nuisance IDs and native EOS. An arbitrary seed-specific bijection
from cue ID to output ID occurs **only in teaching/evaluation labels**; neither
operation implementation nor the bijection is exposed to query preparation,
physical generation, output logits or postprocessing. Train COPY and SWAP
on both orders of each unordered pair.

For atoms in Z/11Z, use pairs {i, i+d} for i=0..10. Offsets d=1,2,3
are sequential training stages (132 prompts total); d=4 is development
and d=5 untouched reserve (44 prompts each). Each of the 55 unordered pairs
belongs to exactly one offset; every atom and operation appears equally.
Known-pair retention changes the wrapper token, not the pair; it is **not**
novel-pair generalization. Development and reserve use the original training
wrapper to isolate composition from nuisance shift. No tuning on either split
in this initial experiment. All three native query modes are predeclared:
`native`, `consistent` signed-permutation ordered residual with same chosen
query sent into preparatory and answer paths, and `angle_control` which
retains the chosen answer pole but controls the preparatory pole direction
at matched angle. Independent reseeded owners per mode; each stage captures
its own actual physical teacher-forward features on its preceding projector,
then updates compact native statistics and compares against clean rebuild.
No artificial target-conditioned role slots, output lookup, teacher prefixes
in evaluation, masks, forced EOS or repair. The diagnostic runner attests
the explicitly selected preparation mode; default route remains unchanged.

For each family evaluate (i,j,COPY), (j,i,COPY), (i,j,SWAP), (j,i,SWAP).
Required exactness is the two correct output IDs followed by native learned
EOS, all with actual mesh events. An order-insensitive deterministic
generator cannot pass even one same-operation reversal pair: identical
input bags have mutually exclusive exact outputs. Report exact sequences,
both-correct order contrasts /22, both-correct operator contrasts /22,
all-four-correct pair families /11, identical-decision collapse, and
unordered correct bag with wrong order; report raw outputs and physical
ticks. First actual training-feature reversal L2 distances measure
separability, not learned composition; positive distance alone is insufficient.
Holdout observations never enter the compact ledger. Full-language and release
claims remain prohibited.

## Deep Research V.6 — crossed context diagnosis and paired native ridge

V.5 confounded pair retention with a new wrapper. Use
`tools/probes/deep_research_v_context.py` on a fresh predeclared panel (seeds
57–59, seed-specific permuted sensory IDs and shuffled pair offsets). All
five offsets remain disjoint, 11 unordered pairs, two operation and two order
variants (44 cases/cell). Teach stages A/B/C, two wrappers tag0 and tag1;
test familiar tag0 and entirely unseen tag2 on both seen and novel pairs.
Seen/tag0 is a **training-prompt diagnostic**; it never counts as independent
generalization. Seen/tag2 isolates wrapper novelty; novel/tag0 isolates pair
novelty; novel/tag2 crosses both. Score known pairs immediately at acquisition
and after C; development at A and C; reserve once, after C. No choice or
tuning based on dev/reserve. Entirely separate fresh sensory and output ID
panel; reserve offset itself randomized per seed. All query/generation calls
use the existing angle-control path, chosen before this experiment.

The ordinary single-wrapper baseline receives only tag0 (half the capture
budget). Ordinary multi-wrapper and consistency-ridge receive the **same**
actual native event rows for both wrappers, at each stage captured on the
previous ordinary multi-wrapper owner. Equal capture budget applies only to
these two matched arms. No per-arm on-policy learning claim. Fit the same
compact sufficient statistics G,C,counts. For each explicitly equivalent
training intent and scoring position, verify both active ledger receipt
digests, same role/order/op and target prefix, distinct wrapper, and all
positions physically eventful. Otherwise skip the entire eventless pair and
count it; no zip of incomplete rows. No validation/holdout labels enter
the fit. Define D rows as h(q,tag0) - h(q,tag1), in actual post-role native
decoder coordinates. Minimize the native summed centered least-squares
objective plus ridge and fixed strength λ=1 times summed ||D W||²:

    (G + ridge I + λ DᵀD) W = C - mean_full_vocab(C)

Only the detached solve changes. Keep contrast Gram and active receipt
identities separately attested; original ledger SHA, cross/counts, native
surface generator and W owner unchanged by proposal. Fold inactive
vocabulary columns with ordinary full-vocabulary centering, block solve,
no full dense RHS; candidate/ordinary full W and contrast matrices still
allocate storage. λ=0 must agree with the ordinary compact solver at native
precision. Report logit-gap energy on physical training contrast rows (not
evidence of free response or context robustness); score native greedy raw
outputs and natural EOS independently. A conservative component gate
vetoes any lost multi-wrapper reserve exact cases, reduced role contrasts,
EOS/event regressions, missing prior competence or longitudinal retention
loss, and requires actual shifted-reserve improvement. No component
result authorizes release or constitutes real-corpus G3.

## Deep Research V.7 — paired sensory site reliability (read-only research)

Fixed, aligned BPE inputs only. Explicit equivalence of paired teaching
*prompts* is supplied by the experiment; this is weak input-pair
supervision, not an unsupervised semantic equivalence detector. Neither
operation/role labels nor answer IDs, output embeddings, readout logits,
responses or holdout prompts enter calibration.

For normalized input token vectors x_{ji}^{(a,b)} at site i, define
c_{ji}=(x_a+x_b)/2, the center of input-equivalent pair j. In FP64,

    B_i = mean_j ||c_ji - mean_j(c_ji)||²
    U_i = mean_{j,k in (a,b)} ||x_ji^k - c_ji||²
    r_i = B_i/(B_i+U_i).

Total population variation is B+U. Retain sites with r>=0.5 (fixed before
evaluation); if total variance is negligible, retain because there is no
evidence of nuisance. No profile if no informative gate. Freeze only A
training prompt pairs, require equal length, unique input observations,
pinned profile digest and exact normalized calibration token-coordinate
digest. Calibration itself rolls back the native owner. This is a fixed
alignment contract: same-length syntactic transport is not automatically
recognized, so it remains experimental.

Two explicit opt-in Flat modes, `sensory_unit` (all sites) and
`sensory_reliability` (learned sites). Both require read-only evaluation,
one native CA3 pole, no multi-hop, no supplied role/filler bindings or
adaptation release. Ordinary training API rejects both; training captures
use the exact existing native production prefill inside rollback followed
by teacher-only physical observations. No default query mode changes.
Construct reversible retained-token sensory text for the native lexical CA3
path; use retained concept labels only for the physical preparatory route.
The **original** prompt remains in dialogue, grounding and response passport.
The ordered residual uses the original positional sequence with gated
vectors zeroed, still running the same signed permutation at every site;
combine with the filtered native pole, existing angle-control prep and
temporal transmission. Actual Flat SLL remains sole native decoder. Attest
profile SHA, active sites, raw ordered and chosen-pole digest at generation.
No surface rewrite, mask on decoder logits, response lookup or output token
injection.

Use `tools/probes/deep_research_v_sensory.py` on seeds 67–69, new randomized
token inventories and pair offsets, wrapper position predeclared as seed
mod 4 (3,0,1). Consequently the learned mask must follow the actual input
frame rather than a hard-coded suffix. Freeze A's 44 same-intent prompt
pairs; teach A/B/C with two wrappers and compare familiar tag0 vs unseen
tag2. Equal physical capture counts, independent per-arm physical owners
and cumulative native last-layer updates. If matched wrappers produce
identical prefill fingerprint and equal physical feature/target rows for
the same intent, consume only one receipt (do not double count identical
state); record duplicate captures/effective event counts separately. An
identical prefill for different semantic identity or contradictory rows
is a hard error. Thus effective statistical sample budget can differ;
compare raw captured and used rows rather than claiming matched
independent sample counts. Same-wrapper seen tests are in-sample, novel
pair and shifted-wrapper reserves are held out. Prespecified same-length
wrapper relocation after C is a separate out-of-alignment challenge, not
calibration or reserve-based tuning. Score both-order/operation contrasts,
EOS, physical events, paired wrapper exactness, exact query-pole equality
and longitudinal retention. Veto if ordinary old competence/role contrast
or EOS regress, or if alignment challenge fails; no release permitted.

## Deep Research V.8 — dual-role selection under variable placement

V.7 fixed-site gating made equivalent contexts physically identical but
could erase an operand when a nuisance shifted position. V.8 tests a
**boundary scaffold**, not a learned natural-language parser. Explicit
marker token pairs are supplied for input span segmentation. No operation
semantics, label mapping, output IDs, or target text enter the selector.
The same input token is preserved outside the marked span and suppressed
inside it. Relative order of all surviving tokens is preserved, then
ordered binding runs on the canonical compact sensory sequence. Native
CA3 receives the reversible selected lexical view, and the same existing
angle-control prep/transmission and sole native SLL beam decoder execute.
The original prompt continues to dialogue/grounding/passport. Opt-in
read-only single-pole modes only, with full physical and rollback receipts.
Normal training API and ordinary live generation refuse these modes.

Calibrate a fixed-position null and a lexical blacklist null on the 44
stage-A teaching **inputs** with a single marked suffix frame; record
marker alphabet, fixed span, nuisance token IDs, source prompt and
sensory-coordinate digests. The dynamic selector uses an explicitly
supplied marker alphabet A and B, exactly one well-formed nonnested
nonempty span. It compacts surviving tokens. The second marker pair B
is known to the scaffold but **not trained by the projector** (annotated
identity upper bound). Marker pair C is not supplied; unsupported,
ambiguous or nonreversible marker selection falls back to original input
and logs reason. This fallback is not accepted alignment competence.

Use `tools/probes/deep_research_v_dual_role.py`: fresh seeds 77–79,
11 cue identities, 11 disjoint output IDs, two ops, six separate marker
tokens, one unused token, native EOS. Seed-specific shuffled vocabulary,
arbitrary cue/output bijection only in teaching labels, shuffled offsets.
For each i in Z/11Z at offset d let (a,b,n)=(i,i+d,i+2d). For each op
compare `COPY a b [ n ]` with `COPY n b [ a ]` (analogously SWAP); same
bag, different operand, different valid answer. Both operand pairs have
offset d, disjoint across A/B/C, development and reserve. Every family
contains both role variants and both ops (44 cases/cell, 22 dual-role
contrasts and 22 operation contrasts). This explicitly defeats a
global token-identity blacklist.

Train both `role_unit` (all tokens) and `role_marker` (dynamic scaffold)
on exactly the same 132 original suffix/A prompts per seed, each arm's
own actual native physical observations and cumulative compact readout.
No fixed-slot/blacklist labels or automatic choice; both are inference-only
causal null probes at the fixed marker-trained W, not separately trained
competitors. Check known pair familiar and joint shifted (before/B) after
acquisition and after C, development familiar after C; final novel reserve
crosses suffix/before × A/B, plus between/B and unknown marker before/C.
Report both-correct dual-role and op contrasts, all-four families, exact
free output with learned EOS, paired same-intent chosen-pole/equal-output
rates, eventless and explicit fallback counts. Controls run suffix/A and
before/B. Same familiar known evaluation is an in-sample diagnostic.
Reject loss of any previously correct unit reserve answer, role/operation
contrasts, EOS/event regression, prior retention loss or unsupported
alignment. No candidate can authorize release or establish general G3
language; held-out marker B is a schema-provided scaffold, C is a separate
unattested marker identity challenge.

## Deep Research V.9 — discover boundary symbols from equivalent inputs

V.8 supplied explicit marker identities. V.9 gives the discovery function
only externally paired same-intent **input prompts**, not marker IDs,
semantic/operation names, targets, response vectors or labels. Its
hypothesis class is one contiguous nuisance span with two distinct
endpoints, minimum span length 3, at most 8 and input at most 64 token
IDs. Given two token sequences a,b, enumerate bounded contiguous deletions
D_a,D_b satisfying:

    a without D_a == b without D_b == r
    choose longest common ordered remainder |r|

Each deletion keeps at least two tokens and excludes endpoint pairs whose
identity also appears in the retained remainder of that observation
(bounded scaffold assumption). Exactly one maximal alignment is required.
No common remainder or multiple maximizers abstain; the run fails closed
rather than learning from silently discarded ambiguous pairs. Count
distinct retained sequence tuples supporting each endpoint pair, require
>=4, enforce globally disjoint marker identities and no duplicate input
observations. Attest input-pair inventory, alignment, span lengths,
support and discovered alphabet with typed digest. This is weak
equivalence supervision with an explicit contiguous-span hypothesis, not
an unconstrained semantic learner. A held-out delimiter comparison to
fixture truth occurs only offline **after** discovery.

Use `tools/probes/deep_research_v_discovered_boundary.py`, fresh seeds
87–91; randomized output/marker IDs and pair offsets. Initial 44 stage-A
prompt pairs: A suffix with one nuisance token vs B before with two nuisance
tokens. Same semantic role contrast families as V.8, no answer IDs enter
the discovery function. Fit the existing bounded role scaffold using
discovered alphabet and original A sensory anchors. Freeze it while
native readout teaches only A/B/C stage suffix/A examples. Each stage 44
distinct physical observations; retain native cumulative compact W.
Early familiar and joint shifted tests, after C all seen families and
reserved novel unordered operand pairs, placements suffix/before/between,
one/two/three nuisance tokens. Marker B was input-calibrated but never
used in native readout teaching. Marker C initially absent from profile;
explicit raw-input fallback is counted separately.

After C freeze the full native projector. Predeclare exactly **four**
input-equivalent calibration pairs from four families in a distinct
development offset (one COPY variant0 input per family): suffix/A
one payload vs suffix/C two payloads. Discover C endpoints by same
maximal-remainder algorithm, require anchor to previously learned A
and new supported pair. Only merge discovered endpoint identities;
recompute detached scaffold with original A anchors, verify fixed
frame/nuisance metadata and original training prompt digest unchanged.
No labels, teaching, W modification, answer lookup or reserve fit during
extension. Discovery and evaluation roll back the owner; install exactly
the new pinned sensory profile and verify the W digest and exact owner
restoration when toggling back to the prior profile. Test C before/between
placements and longer payloads on completely disjoint reserve
unordered operand pairs. After extension C is no longer unseen to the
sensor, but remains untrained in the native readout. Compare before/after
on the same W and same reserve cases, and verify old A/B supported paths
retain identical chosen poles, actual output IDs and learned competence.
Do not count initial unsupported fallback cases as recognized boundaries.
Report dual-role same-bag meaning contrasts, operation contrasts,
fallback/eventless/native EOS and raw responses. Incomplete novel
composition still vetoes release. No claim for natural language, G3,
unannotated semantic equivalence, arbitrary noncontiguous or nested spans.

This protocol uses an input-only adaptation comparison at fixed W, not
another separately trained raw-unit baseline; V.8 supplies that comparison.

## Deep Research V.10 — semantic permission for boundary suppression

V.9 recognizes a marker identity, not permission to erase every span.
Controlled DSL canary: `COPY a b [ NOTE x ]` is equivalent to plain
`COPY a b`; `COPY a b [ SCOPE x ]` changes the second operand to x
(SWAP reverses output order). This is a symbolic scope test, NOT actual
ASOF world-version semantics. Both mode tokens and payload IDs are input
tokens; native projected output labels teach the task only. The scope
selector receives no target token, output labels, response embeddings or
reserve judgments. Explicit grammar hypothesis: one known marker pair,
exactly two interior tokens (mode and payload), span scopes over whole
command. Other shapes (including unclosed/nested or longer spans) and
unseen modes are untouched with a reported fallback. Do not extrapolate
this grammar to natural language or real version qualifiers.

Fresh seeds 97–99, randomized IDs and disjoint effective unordered operand
pairs per stage/development/reserve. Per family a=i,b=i+d,x=i-d so both
effective operand pairs (a,b) and (a,x) are at same offset d; NOTE/SCOPE
and COPY/SWAP create 4 cases/family, 44 per cell. First learn boundary
identity from 22 stage-A NOTE input pairs as in V.9, common to both
strategies, no output label. A/B markers input-calibrated, B not taught
to the native readout. Then draw four distinct stage-A families without
observing results (random fixed seeded sampling). Compare at the exact
same **four additional input judgment budget**:

- Positive-only: four equivalent plain/NOTE pairs.
- Informative: two plain/NOTE equivalent pairs, one plain/SCOPE
  different-intent pair, and one equivalent SCOPE relocation pair,
  identical outside base and span content, suffix/A vs before/B.
  This is a deliberately designed informative query panel where marker-only
  and scope-aware rules disagree, not an autonomous query-selection claim.

For a mode permit deletion iff >=2 distinct positive base observations
and zero negative ones. Negative evidence protects a mode. Permit
canonical transport of protected content only when a positive relocation
receipt establishes one reference suffix and attested marker identities.
Conflicting, insufficient, malformed or unsupported evidence abstains
with unchanged sensory input. Scope transport preserves mode/payload
tokens verbatim and relative base order, canonicalizes only boundary
syntax to the attested reference markers. It cannot authorize transport
to an unknown marker or payload structure. Attest immutable boundary
and scope policy digests, equal judgment counts, preserved positions,
actual selected IDs, fallback and native chosen pole.

Single native readout trained under positive-only on A/B/C suffix/A
prompts (132 per seed, 44/stage). Verify all 132 selected teaching views
match informative policy exactly, plus four actual independent physical
feature captures per stage with exact equality; parity captures not
included in fitting. Freeze W for all arm comparisons. Compare
positive-only conservative fallback vs informative policy vs
unsafe marker-only deletion on same final native W; the last is a causal
inference-only null, not separately trained. Both scope policies use new
opt-in read-only `scope_gate`, marker null uses existing `role_marker`.
No default changes or live training activation. Actual Flat retains sole
native SLL choice and native EOS, original dialogue prompt and grounding.

Score known familiar and joint shifted at acquisition/after C, final
novel reserve suffix/before × marker A/B, plus between/B. Unknown
mode and malformed-unclosed span separate fallback probes, correctness
not treated as accepted semantic competence. Report mode-sensitive
NOTE/SCOPE contrasts (identical base/payload, changed mode and correct
answer), operation contrasts, protected-token false deletion using
both original kept-position and actual retained content IDs, fallback
and accepted-exact separately, paired same-intent pole/output equality,
old competence and eventless/EOS. Veto any protected false deletion
or unsupported mode acted upon, any loss of prior competence, and
incomplete novel composition. No claim that explicit non-equivalence
supervision was unnecessary, nor that scope content is universally
inert/meaningful outside this controlled grammar.

## Deep Research V.11 — coverage × mixed-readout diagnosis

V.10's semantic scope selection was safe but novel composition weak.
V.11 distinguishes (a) directional training coverage, (b) total objective
mass and (c) competition between modes at the one native output matrix.
Fresh seeds 107–109, new vocabulary and offset panel; same V.10
informative scope policy fitted from paired inputs only (same common
boundary calibration and four scope judgments). No reserve tuning.

For each family (a,b,n) add orientation (a,n,b); NOTE/SCOPE effective
operands swap for the matching operation. Both effective unordered pairs
stay in the same offset, no train/novel reserve overlap. Full panel has
88 cases per stage (two input orientations, both ops and both modes);
sparse subset is the original 44 cases per stage. Each mode in the
full panel covers 22 directed operand pairs (both directions) per offset.
Generate all 88 physical teacher captures at each A/B/C stage on the
same predeclared previous **full-shared** projector. All arms consume
subsets of these exact observations, no per-arm on-policy capture claim.

Five predeclared detached fit arms:
- shared sparse: both modes, original orientation only;
- shared sparse mass: same exact sparse rows, double objective mass
  (mathematically equivalent for summed native ridge to λ/2, no forged
  duplication or extra physical captures);
- shared full: same mode mixing, both orientations;
- isolated sparse and isolated full: independent NOTE/SCOPE last-layer
  readouts from their respective captured rows, corresponding coverage.
  These are **offline mode-oracle experimental panels** only: install
  one W for NOTE prompt inventory, another W for SCOPE prompt inventory,
  score strict native free generation separately, then join receipts.
  No mode-conditioned model, router, output selection code or multiple
  decoder release claim. These diagnostic comparisons can establish
  whether fitting other-mode rows affects a mode's behavior, not that
  a multi-decoder architecture should be deployed.

Readout geometry computed on actual post-role native 516D event features:
FP64 SVD numerical rank (relative threshold 1e-6), spectral-entropy
effective rank, mean-vector cosine, squared principal-angle overlap
(sum of cos² angles divided by min rank), per-position overlap for
complete eventful sequences and L2 for matched first positions within
same true stage/family/operation. These are geometry diagnostics, not
physical causal importance or latent interpretation. In the fixed captured
feature coordinates separately calculate raw linear XW teacher margins,
NLL and isolated-correct cases flipped by mixed W; these are readout-only
proxies, not native dynamic score distributions or free correctness. No
label/target provided to sensory selector or free decoder.

Evaluate crossed known A immediately and after C, all 88 reserve
novel-pair prompts both familiar and crossed wrapper/marker, five arms
and all seeds. Score exact native greedy EOS, semantic contrasts,
protected-scope deletion, paired same-intent equality, lost/gained exact
cells, and matched A retention. Full and sparse differ in genuine
training coverage AND physical sample count; the doubled sparse
objective-mass null controls ridge scaling, not an equal-data
independent sample comparison. Isolated vs shared compares the same
mode's physical rows with or without the other mode's data. Do not
attribute extra accuracy to a unique mechanism if both differences
operate. Never install isolated arms outside offline diagnostics.
No release based on these tiny fixture comparisons.

## Deep Research V.12 — input-only directed coverage under physical budget

V.11 suggested actual bidirectional coverage mattered more than objective
mass or isolated readout. V.12 asks whether a **half capture budget** can
retain both orientations without teaching both operation variants for
every directed pair. Fresh seeds 117–119, V.11 balanced 88-prompt pool per
stage, same disjoint effective operand pair splits; unchanged learned V.10
informative scope selector. InputOption exposes only case ID, prompt and
given fixture input-pair metadata (block, mode, operation, orientation),
never sequence labels/target IDs. Blocks are predeclared by the stimulus
design, not discovered from natural language.

Per block (family, mode), four prompts = two operations x two orientations.
Half-budget strategies take exactly one orientation per operation, two
observations/block; the constrained strategies enforce opposite orientations
across the two operations. Thus with 44 cases per stage they cover all
44 mode/family/orientation cells and, in this synthetic fixture, all 22
effective directed operand pairs per mode. Effective output-operand counts
are an offline audit only, not selector input. Controls:
- sparse: both operations at original orientation;
- random: seed-local random orientation per operation, same family/op
  quotas, can miss one orientation;
- structured: alternating complementary assignments by family index,
  mode and stage, no geometry;
- D-optimal: greedy choose between the two complementary assignments,
  with only cheap input sensory geometry;
- full: both orientations and operations, 88 captures/stage, a deliberately
  twice-cost reference not a matched-budget competitor.

Prompt geometry z (128D) concatenates unit lexical sum of canonical selected
input token vectors and unit signed-permutation ordered vector, scaled
by sqrt(2). This is a sensory proxy, not actual SLL event features.
Initialize A=0.1 I and update sum z z^T for previously selected inputs.
For each block compare 2-row candidates Z via
log det(I_2+Z A^{-1} Z^T) using FP64 Cholesky solves; greedy not globally
optimal and not guaranteed to improve native outcomes. Aggregate
prompt geometry Gram is separate from native readout statistics. Strict
incoming exact symmetry/finite/SPD verification. Newly computed known
symmetric rank update may exhibit FP64 BLAS asymmetry below 1e-12
(observed 5.55e-17 in initial no-reserve smoke); canonicalize only that
new update by averaging with transpose, never repair supplied prior.
All selector calls wrapped in full rollback with physical tick zero.
D-optimal computes 88 candidate geometry vectors/stage, other half arms
44 selected vectors only; charge their elapsed selector time, not
fabricated equal compute. Selection replay on fresh owner checks exact
selected case IDs and prompt Gram SHA, exports candidate inventory digest.

Each arm now captures only its selected prompts on its own previous
cumulative W (per-arm feedback, no shared full candidate pool capture).
Exact count 44 per stage for four half arms, 88 for full. Charge actual
native exploratory prefill + one production free step AND all teacher
physical ticks from capture; snapshot rollback does not erase executed
work. No unselected native teacher/generation calls for selection.
Record total physical acquisition cost separately from subsequent free
evaluation, eventless and compact persistent statistic bytes. Cumulative
compact update must remain bit-exact vs clean native rebuild of same
selected physical rows. Compare all arms on prior known A crossed
immediately after A and after C, all novel reserve 88 prompts each
familiar and crossed. Report paired exact/role contrast/EOS/scope
protection, coverage cells, actual acquisition ticks and retention;
all arms one shared native decoder, no oracle runtime routing. No
reserve-based parameter choice or new activation; full G3 and actual
online synaptic learning not evaluated.

Reproduce:
`python tools/probes/deep_research_v_active_coverage.py --output /tmp/active-coverage-v12.json --evidence-dir /tmp/active-coverage-v12-evidence`.

## Deep Research V.13 — contrast-complete acquisition and graph coverage

V.12 showed all directed input cells alone do not recover full
operation×orientation×mode composition under half acquisition budget.
Use `tools/probes/deep_research_v_contrast_blocks.py` on fresh seeds
127–129, V.11 complete 88-prompt candidate pool per stage and unchanged
informative scope selector. Externally given stimulus family groups have
8 prompts each: two semantic modes × two operations × two orientations.
Use the same target-free InputOption interface; no output label, native
score, holdout prompt or answer informs acquisition.

Infer raw common atom IDs for each input family: intersection of token-ID
sets across its eight prompts minus tokens common to the entire stage
pool. In this fixed synthetic grammar the remaining three IDs per family
are its input atoms; require exactly 11 globally. The undirected clique
per triple is an **input co-occurrence graph**, not the gold effective
operand graph. Degree exposure weights full block 2, partial 1,
proportional to 8 vs 4 raw input cases. Accumulate graph degree/edge
history of selected families across stages only. For bounded 11-family
search enumerate all feasible complete/partial block choices. Maximize
lexicographically (current atom count, largest connected component,
atoms anchored by complete blocks, minimum cumulative weighted degree,
new cooccurrence edges, negative cumulative degree square sum). Ties
resolve by sorted deterministic combinations. This is exact only for
these bounded feasible choices and declared objective, not global
optimality of native learning. Partial blocks use the same fixed
complementary operation/orientation allocation as V.12.

Predeclared arms:
- dispersed D-optimal (V.12 reference): eleven partial blocks, 44 cases;
- complete random: five entire families and one partial, 44 cases,
  seeded choice of six families with fixed partial allocation;
- complete graph: same five entire + one partial, exact graph-selected
  from 2,772 choices;
- hybrid graph: two entire + seven partial, 44 cases, exact graph-selected
  from 1,980 choices;
- full: all eleven entire, 88 cases, deliberately double-cost reference.

Selector runs in complete rollback, no native physical ticks; no
unselected physical teacher or generation calls. Each arm captures only
selected cases on its own preceding native W, cumulative compact solve
must agree bit-exact with clean rebuild. Charge actual native exploratory
prefill and one-step plus teacher physical ticks as in V.12. Same raw
physical budget for the four half arms; different selected graph and
coverage, not fixed common native rows across arms. Preserve and replay
selected case IDs, graph SHA, and D-optimal geometry SHA on a fresh owner.
Evaluate previous known A crossed immediately and after C, all 88
reserve prompts in familiar and crossed formats. In addition to exact
sequence + native EOS, measure all-eight complete family closure /11
per seed and both-orientation contrasts /44, independent protected
scope deletion/fallback and retention. Keep all failed free responses.
No tuning on exposed reserves and no activation on incomplete
composition. This is a fixed synthetic block design, not discovered
natural-language semantics or G3 validation.

## Deep Research V.14 — reuse the actual first native distribution

The existing V.4–V.13 acquisition observes the production first empty-
role-prefix distribution, restores its *before* snapshot, and computes
the identical first teacher distribution again. The exploratory first
step is physical work and was correctly charged in V.12–V.13. V.14 is
an opt-in acquisition experiment, not a change to beam generation or
native learning. On a fresh disposable CPU receiver, record the exact
post-distribution snapshot **inside** the first distribution observer,
before beam token choice, SON assessment or any branch-side update. No
label enters production prompt preparation or the distribution observer.
Restore that snapshot, not the post-generation snapshot; continue at
position 1 on explicit training-only target prefixes. The first target
labels the already observed feature, never a reconstructed feature. If
first/continuation positions lack a native Mesh event, omit their rows
and charge the real physical ticks regardless.

For each candidate, enforce the complete ordered vocabulary, finite raw
scores, position and prefix, contiguous physical tick IDs, actual source-
tagged frame tensor/chemistry hash, native ledger frame hash, L5, decoder-
coordinate feature digest or eventless flag, projector/coordinate binding,
full logical runtime state SHA (including all serialized RNG streams),
exact post-snapshot restore and full owner rollback. Reject on any
mismatch; never silently repair a row. The comparator runs the unchanged
legacy acquisition separately from the same owner, compares exploratory
and recomputed first distribution, then all actual teacher positions,
and demands identical TrainingCapture digest. This is proof on tested
trajectories, not an unconditional equivalence theorem for arbitrary
future runtime generation options or mutable snapshots.

Debit acquisition by observed physical clock, not feature count. Let P
be production prefill before first forward, F the first native forward,
T the measured after-distribution production tail, and C the real teacher
continuation. Legacy costs P+2F+T+C; candidate costs P+F+T+C. Their exact
measured difference must equal F. TrainingCapture.physical_ticks still
counts F+C (the actual observations consumed by the fit); reused F is
part of production work and **not** debited twice. A paired verification
run physically incurs the sum of both arms; report independently from
the candidate-only acquisition budget. No inference speed, joule or
GPU claim is implied by fewer executed ticks; snapshot hashing/copying
and restoration have their own wall and memory costs.

`tools/probes/deep_research_v_reuse_prefill.py`: fixed fresh seeds 137,
139, 149; V.11 full 88 familiar NOTE/SCOPE COPY/SWAP cases per stage over
three stages, no acquisition selection and no reserve tuning. Capture
both paths for every identical input at the same owner, check detached
clean W and compact cumulative rebuild bit-exact each stage. Independently
run the strict native free generator under both projectors on prior known
A crossed after A and C, and both novel reserve cells after C; require
identical complete reports including errors, EOS and physical debit.
Preserve raw paired receipt hashes and free outputs. Include separate
actual eventless, stochastic-neuron and exceptional rollback tests. This
is parity and acquisition accounting on the tiny synthetic fixture,
not generalization improvement, G3, live plasticity or release approval.

## Deep Research V.15 — physical debit allocation by observed prefix

Use the V.14 first-distribution reuse on a fresh synthetic scope panel,
seeds 163, 167, 173, 88 input prompts per stage, three stages. Expose
only InputOption prompt and operation/mode/orientation/block metadata.
Create a deterministic seeded, nested order: rotate block order and
operation/mode cells; first 44 cover one orientation per operation/mode
for every family; next 44 cover complementary orientations. No
output/teacher-feature/holdout feedback or physical tick during selection.
Preserve original candidate order for acquisition. Pre-register:

| Arm | Full three-position observations | First-position only | Physical acquisition ticks/stage |
|---|---:|---:|---:|
| legacy44 | 44 | 0 | 616 |
| reuse56 | 56 | 0 | 616 |
| balanced74 | 41 | 33 | 616 |
| broad86 | 31 | 55 | 616 |
| full88 (more-cost reference) | 88 | 0 | 968 |

Legacy first 44 uses unchanged V.13 capture (14 native ticks each).
Other arms charge observed production prefill + first (5 ticks) and
actual remaining teacher continuation (6 ticks for full). The costs
are a fixture hypothesis from V.14, not a universal scheduler: reject
on any measured mismatch, do not impute or refund work. Every admitted
input is captured once on its arm's preceding W. Partial observations
use only the first real native feature/label (eventless rows censored),
never charge or insert fabricated continuation/EOS; record omitted
positions distinctly from physical eventless observations. Allocation
changes both number of inputs and first/continuation exposure; no
causal claim that missing EOS alone explains a performance difference.

Use the existing compact cumulative projector, exact clean rebuild for
every stage, binding/rollback checks, independent native free generations
on known A crossed after A and C and both novel reserve cells after C.
Compare each equal-cost candidate against legacy44; for prefix policies
also against reuse56. Full88 costs more and is a quality reference,
not matched budget. Report exact free answers, learned EOS, eventless,
retention, per-block closure, scope veto, paired gains and losses; no
promotion solely on an aggregate improvement. Actual observed prefix
traces and costs in `reports/research/position_budget_v15`.

## Deep Research V.16 — transactional native version admission

Opt-in `native_revision.append_native_revision` is an isolated bounded
CPU DualHippocampus experiment. The immutable journal carries only
EpisodeVersion metadata and NativeVersionBinding; no values or tokens
are stored in the separate journal. Pass exact expected journal and
logical owner SHA; caller supplies directed semantic key, source
chronology, world interval, recorded-at time and explicit supersession.
Use existing `store_episode` to allocate actual DHT owner and replay
payload; never construct DHT ID or inject answer evidence. Before write
validate all existing journal bindings, lineage and spare resident and
DHT capacity; refuse pressure rather than delete history automatically.
No concurrent writers; not a persistent distributed transaction.

Require one additional live resident and DHT ID, unchanged prior episode
bytes/epochs/addresses and CA3 matrix bytes, exact new native binding,
unchanged global CPU RNG. Snapshot and restore the whole logical owner
and RNG on native rejection, exception or validation failure; return new
journal only after all checks. Full owner pre/post digests and journal
pre/post digests form an audit receipt. A failed restore is an error,
not approval or permission to continue using a damaged receiver. Tested
rollback includes exception after physical write and tampering an old
payload. No claim that factual metadata is autonomously inferred or that
CA3 synaptic plasticity has been upgraded; only native episode storage
and current/historical selection ownership are changed in this probe.

`tools/probes/deep_research_v_native_revision.py`: seeds 179,181,191,193,197,
eight distinct families, three successive native observations each
(intentional exact per-family address collision; half A→B→A, half
retrospective effective-time correction). At each stage evaluate actual
DHT/PPR/CA3 continuation evidence for current, historical effective time,
knowledge-before-latest, retroactive world-1, and never-known. Add one
independent contested observation per seed; require abstention and never
inject a candidate absent from native recall. Separate capacity refusal
and stale/duplicate/tampered post-write rollback tests. This is native
memory evidence, not free natural-language generation or G3 validation.

## Deep Research V.17 — matched-byte temporal order interaction

Native `DualHippocampus.tick` read-only trajectories on disposable CPU
receivers, same actual EC event input for native MergedLaplaceBank and
research shadow. At each tick require exact owner clock increment and
bit-exact native recurrence `alpha * state + x`. Strict common initial
owner restore for each trial and final rollback. No shadow state feeds
native physiology or output; no synthetic speech or G3 claim.

Eight 32-wide FP32 state vectors (1,024 bytes), eight FP32 decay factors
(32 bytes), no extra trained projection. Keep seven native linear
channels, reuse channel 3 as intermediate trace m; replace only scale 6
with slow order-sensitive z. P is a fixed one-coordinate circular shift.
`m' = alpha_3*m + x`; `z' = alpha_6*z + m*P(x) - P(m)*x` (old m,
elementwise products). Symmetric sham is the same state and coefficients
with `+` instead of `-`. Native eight-linear channel arm and identical
bag (order-invariant, repeated vector for width) complete the controls.
Persisted tensor state and coefficients matched; no claim that extra
interaction operations have the same wall/energy cost.

Synthetic task: two role-marked events A and B, independent family
content, gaps 1/4/12, common distractors and delayed zero/nonzero ticks;
paired A→B and B→A have exactly same event multiset and readout time.
10 disjoint train families per seed with delays 0/8/32, 10 heldout
families with 0/8/32/128. Train detached identical-width linear readouts
for order and first event vector only; report exact per-delay decisions,
both-order family success, cosine and MSE. First panel seeds
211/223/227/229/233 uses standardized ridge .1. To avoid a weak baseline
confound, a separate fresh panel seeds 239/241/251/257/263 applies
five-fold training-family-only selection among raw vs standardized
features and ridge .01/.1/1/10/100 for each arm/each task. No heldout
feedback used in selection. Report both panels including losses, not
just the favorable fixed-ridge comparison. Data in
`reports/research/temporal_order_v17{,_calibrated}/`. This is a
representation-level comparison under native EC trajectories, not a
verified behavioural integration into SLL or replacement of hippocampus.

## Deep Research V.18 — native delayed credit receipt and smooth local sensitivity

Two deliberately separate experiments. `NativeDelayedWindow` is a
bounded deterministic CPU GenesisSynapse/USNeuronPool adapter, external
clock, fresh eligibility reservoir and exclusive disposable owner. Drive
actual binary pre-events through native `drive`, observe actual
USNeuronPool output spikes/error, advance synaptic time once, then native
learn at DA=0. No direct eligibility overwrite or invented labels. During
explicit silent local interval advance native synaptic time once per tick,
without weight decay or new teaching; this is not a full organism idle
simulation. Bind receipt to actual observation, exact owner/neuron/trace
digests, unique process-local nonce and elapsed tick count. Consume
exactly once with native `learn` at zero current error/pre/post and signed
phasic DA, dt=0 because elapsed-time owner already charged the ticks.
Check no masked contact weight change, no extra eligibility/pre/post/
spine-age/resource clock debit, and unchanged neuron. Reject stale,
malformed, wrong-owner and consumed receipts; rollback exact owner on
failed native write, no new receipt. Compare paired DA −1/0/+1 after
actual delays 0/1/5/20, two fixed neuron thresholds, five seeds. Observe
signed alignment relative to zero DA and any noneligible heterosynaptic
spill, not just mean weight norm. Native delayed DA existed beforehand;
new contribution is observation-bound transactional provenance and tests.

Separate smooth reduced-model oracle: h'=tanh((leak I+W)h+x), W from
scaled detached native contact matrix, loss 1/2(b·h−target)^2. Exact
BPTT vs online block-local sensitivity: for each edge post i/pre j keep
S_{k,ij} only within postsynaptic block of size B. Update with actual
model derivative diag(1−h'^2) times local recurrent transport and direct
δ_ki h_j contact. Gradient = terminal error × b·S. Use 1/2/4/8 blocks on
eight-neuron two-node disconnected and dense graphs, delays 0/1/5/20;
full B must match autograd and B=2 exact on disconnected two-node
contacts. Compare cosine, relative error, matched norm gradient step,
trace bytes and actual model loss. Trace size B*n*n, not total BPTT or
hardware memory. These are smooth model gradients, NOT gradients of a
native hard-spike or full recurrent mesh trajectory. No native weights
updated by model sensitivity. Preserve raw receipts, errors and
negative limitations under `reports/research/delayed_credit_v18/`.

## Deep Research V.19 — version-safe native sleep admission and priority

Opt-in bounded tiny CPU receiver, V.16 journal, actual native
DualHippocampus.sleep_cycle with controlled ACh .2/Ado .9, REM off,
provenance-only CA3 transitions. Use the actual production
`ZiwagoOrganism._swr_language_replay_writer`, not a replacement decoder.
At each native callback verify real resident payload object, exact
native binding, explicit bitemporal resolution and no duplicate in
window; current-only gate rejects unbound, stale, contested or unknown
versions before apical writing. Whole core rollback on failed writer.
Verify base/core dendritic and native SLL projector weights unchanged,
no chemistry ticks fabricated. Replay attempt count is selected native
SWR episode callbacks, not elapsed physical organism ticks. This direct
controlled sleep seam does not claim spontaneous NREM or free language.

Five seeds293/307/311/313/317, eight families, two observed versions each
(same within-family address), one contested independent pair, old errors
.6 vs current .1 as declared stale-priority stress. 12 native windows of
4 attempted episodes per arm, same actual native RNG and selected IDs
for all-writer, current-gate and matched random writer count. Preserve
raw current/stale write counts, apical full registered-vocabulary top1
and margin vs stale, current/historical DHT evidence and contested abstain.

First panel shows gate can starve behind legacy native sampling. On
fresh seeds331/337/347/349/353 add opt-in current-seeded priority:
restrict only native preflight SWR probability mass to actual current
resident version IDs; use unchanged native contiguous window, RNG,
ACh/Ado gates and version writer veto for any neighboring stale episode.
Restore the temporary research preflight hook exactly. If no eligible
current seed, report native-attempt fallback with no authorized writer;
never fabricate a version. Compare to same native attempt count and
seeded-window random matched writer count, explicitly charge every
attempt and actual write. No inference bypass, no automatic promotion.

## Deep Research V.20 — observed successor feature map and confirmation

Opt-in `fit_successor_map` uses V.16 journal, exact current native bindings,
actual distinct source/trajectory step receipts and provenance-adjacent
previous tick. No DHT graph-proximity shortcut. Every explicit calibration
lineage must contribute at least one uniquely eligible native transition
in same scope. Feature is actual resident informative bipolar CA3
population. Learn detached nearest exemplar, ridge successor matrix and
signed sparse coordinate map from actual paired CA3 vectors. A coordinate
map requires one-to-one assignment, absolute correlation ≥.5 and gap
≥.25 for every target coordinate; otherwise abstain. No target answer
words or native decoder score paths. Model/journal digest pinned and
heldout lineage forbidden from calibration. No native weight mutation.

Fresh seeds359/367/373, two synthetic regimes (hidden signed permutation
and nonlinear XOR negative control), 20 calibration trajectories and 8
separate heldout trajectories per regime/seed; each two actual native
resident observations with contiguous source chronology. Source cue is
actually recalled through native DHT, then freeze all feature proposals
before a separate real next-stimulus native recall. Report bit accuracy
and exact next-feature prediction separately from confirmation. A budgeted
confirmation on separately observed recalls requires unique current
same-scope feature match (cosine ≥.9 with gap ≥.1) AND exact observed
native forward adjacency. Unknown, stale, wrong, ambiguous, unobserved
or absent native recall abstains. Never insert an episode or emit a
fact; confirmation only after observed evidence. Shared target recall
per heldout stimulus is not a physical organism tick or future oracle.
Raw results in `reports/research/successor_map_v20/`; no live G3 rollout
or automatic promotion.

Follow-up independent seeds379/383/389 at 40 calibration trajectories
and eight heldout per seed/regime test whether the same hard coordinate
margin can admit a larger signed-permutation sample. Keep thresholds and
arms unchanged; no threshold relaxation on the initial failed map.
Include the initial small-sample and larger results separately.
