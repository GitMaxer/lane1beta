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

### Экспериментальная память переходов · проверка на парных перестановках

[Протокол и таблица](../reports/research/successor_trace/README.md) ·
[генератор](../tools/probes/successor_ab.py) · [автономная проверка](../tools/probes/audit_successor.py).

Лексические серии A и B из `native_full_vocab_retention.panel(size="tiny")`
общие для двух вариантов. Перед обучением на R копируется одна и та же W.
В варианте A запрос штатный, в B включён `successor` при записи обучающих
признаков R и при свободной генерации. Захват учителя использует только
train. Для каждого варианта заново вычисляется centered Ridge с λ = 0,1
по физическим признакам A+B+R. Матрица содержит все 50 257 столбцов, но
столбцы без обучающих меток у этой цели одинаковы. Отдельно проверяются
перенос при фиксированной W и циклический сдвиг записываемых значений.

Единица успеха — ровно два решения [ожидаемый цвет, EOS] при наличии события
на обеих позициях. Пара успешна, когда верны оба ответа по одной сцене.
Группа успешна, когда обе пары верны после взаимной замены цветов.
Сценарии с задержкой и с разрывом между объектом и свойством считать
отдельно. Повтор соседних токенов, немедленный EOS, пропуски Mesh,
дополнительные окна, число физических тиков и смена направления входа
проверяются по полной трассе. Удержание означает сохранение правильных
ответов на лексических примерах после дообучения проектора на R.
Между вопросами состояние восстанавливается. Тест не измеряет длительную
память между репликами, пластичность во сне или качество диалога.

### Разрыв между ключом и свойством при фиксированном проекторе

[Протокол и воспроизведение](../reports/research/multiscale_trace/README.md) ·
[генерация](../tools/probes/multiscale_ab.py) · [проверка](../tools/probes/audit_multiscale.py).

Сравниваем A (`successor` прошлого опыта) и B (`multiscale`) на одинаковых
84 вопросах на seed. Из них 80 ролевых и 4 лексических. В обоих режимах
используется одна W из прошлого B для данного seed. Калибровка берёт
только четыре пары лексических входов train. Разметка расстояния,
роли, цветов и перестановок служит для проверки. Режим C с поворотом
осей повторяет 12 вопросов. Сравнивать C только с `B_control_subset`.

Разрыв g равен числу событий между первым появлением ключа и целью
после фильтра `clause_content_ids`. Правильная задержка d = g + 1.
Это отдельная метрика. Результат генерации засчитывать по точной паре
решений [цвет, EOS]. Отдельно публиковать точность на всех 80 вопросах,
на 68 основных (g от 0 до 7), вне окна (g = 8), с отвлекающим цветом
и со второй палитрой. У каждой сцены два вопроса и две перестановки.
Повторение текста на другом seed не создаёт независимый языковой пример.
Замер с выключенным обучением проверяет чтение и откат состояния.

### Двунаправленная проверка связей с конкурирующими предметами

[Отчёт и артефакты](../reports/research/reciprocal_binding/README.md) ·
[генератор](../tools/probes/reciprocal_ab.py) ·
[аудитор](../tools/probes/audit_reciprocal.py).

На каждом seed A (`multiscale`) и B (`reciprocal`) получают 64 одних
и тех же вопроса при фиксированной W. Половина вопросов из прежнего
опыта. Для них все поля A сверяются с прежним B. В каждой из 15 ролевых
групп есть два запроса и обе перестановки цветов при сохранении
мультимножества сырых BPE. Лексические четыре вопроса учитываются отдельно.

Серия `distractors` охватывает 28 вопросов с цветом перед посторонним
существительным. Серия `all_conflicts` включает также по четыре вопроса
с отрицанием и вложенной предикацией. В `all_roles` входят все 60
ролевых вопросов. Требуются точный ответ с EOS, число найденных целевых
позиций, полных сцен и перестановок, а также попарные улучшения и потери.
Верный цвет с чужой позиции засчитывается только в точности текста.

Контроль C циклически сдвигает только векторы носителей обратной памяти.
Контроль D отключает правого соседа. Сравнивать их с `controls` у A и B
на тех же 12 вопросах на seed. Прямые задержки и оценки совпадают для
всех режимов. Если задержка не изменилась, проверяются совпадение входа
первого решения, токенов выхода и отпечатков реальных наблюдений.
Повторный расчёт с `--assets` восстанавливает направление прямого чтения
через двойственную форму Ridge и проверяет обратные оценки по сырым BPE.

### Знак и вложенность при одинаковых весах

[Материалы](../reports/research/signed_binding/README.md) ·
[генератор](../tools/probes/signed_ab.py) ·
[аудитор](../tools/probes/audit_signed.py).

A (`reciprocal`) и B (`signed`) проходят по 64 вопроса на seed.
Из них 32 повторяют предыдущий опыт и сверяются с его записями B.
В каждой ролевой группе меняются запрашиваемый предмет и назначение
цветов. При перестановке сохраняется мультимножество исходных BPE.
Отдельно считать ответы с EOS, совпадение позиции, пары, обе перестановки,
исправленные ошибки и потерянные ответы.

C (`signed_unsigned`) делает все знаки положительными. D (`signed_flat`)
убирает переадресацию к вложенному предмету. Сравнение A–D проводить
на `cross`, по 16 вопросов на seed. E (`signed_erase`) заменяет
отрицательные записи нулём. Сравнивать с B по `erase_subset`, по восемь
вопросов на seed. Метрики этих подмножеств не складываются с общей
панелью. Независимые метки знака и принадлежности позиции в аудиторе
недоступны генератору. С `--assets` дополнительно пересчитываются
прямые прогнозы, обратные оценки и все вклады ядра в скалярной форме.

### Повторная проверка после разбора ошибок с which

[Дополнительный опыт](../reports/research/signed_binding/resume/README.md) ·
[генератор](../tools/probes/resume_ab.py) ·
[совместная проверка](../tools/probes/audit_resume.py).

Вариант F (`signed_resume`) повторяет 64 вопроса и получает ещё восемь.
У B повторяются исходные четыре с `which` и все восемь новых. Остальные
сравнения B используют зафиксированные данные первого опыта. Принимаются
только точные SHA-256 опубликованных исходных трасс. Для новой генерации
проверяется текущая версия ядра. Сравнение на новых вопросах B и F
считать отдельно от исходной панели. Выбор механизма после разбора
ошибки делает четыре исходных вопроса регрессионными.

### Индукция грамматических операторов

[Генератор](../tools/probes/operator_ab.py) ·
[проверка](../tools/probes/audit_operator.py) ·
[протокол и ответы](../reports/research/operator_memory/README.md).

Режим `induced` принимает только явно переданные пары наблюдений
через `observe_operator_pair`. Оба флага обучения должны быть включены,
требуется `configure_online_learning(enabled=True)`. Внутри оценочной
транзакции запись запрещена. Следующий вызов генерации не обучает
операторы. Без `operator_memory` режим начинает с пустой таблицы.
При восстановлении снимка без неё старая таблица очищается.

На каждом seed используются пять условий с одним и тем же декодером.

| Этап | Знак | Покрытие |
|---|---|---|
| A | `signed_resume`, встроенные отрицания | 16 повторов и 24 новых вопроса |
| B | 40 осмысленных пар | 72 повтора и те же 24 новых вопроса |
| C | Пустая память | 16 контрольных вопросов |
| D | 40 пар, половина исходов переставлена | Те же 16 |
| E | 40 пар со сменой смысла двух вымышленных слов | 8 вопросов с этими словами |

A сверяется с предыдущим F по всем полям на 16 повторах. В `paired_A`
ещё 56 ответов взяты из того F по точным SHA-256. В новом запуске до
снимка прогревается кеш токенизатора, поэтому отпечаток всего состояния
между опытами может отличаться. В каждом опыте после вмешательства и в
конце требуется восстановление собственного исходного отпечатка.
У E дополнительно считается число случаев, где B выдал ожидаемую пару
`[цвет, EOS]`, а E выдал противоположный цвет с EOS. Основная разметка
вопросов при вмешательстве остаётся исходной.

Для проверки выполнить `python tools/probes/audit_operator.py`.
Аудитор связывает подтверждённые архивы со свежими результатами,
сверяет порядок примеров, инвентарь токенов в перестановках, ошибки
прогноза, состояния памяти, сырые решения и отсутствие изменений W.
Режим `--assets` дополнительно пересчитывает сенсорные проекции по BPE,
прямые прогнозы, обратное чтение и знаковые вклады. Запускать через
`tools/limited_run.py` отдельно от других тяжёлых процессов.

### Непрерывный поток без разметки связей

[Генерация](../tools/probes/stream_ab.py) ·
[Проверка](../tools/probes/audit_stream.py) ·
[Стресс-тест порядка](../tools/probes/stream_order.py) ·
[Результаты](../reports/research/operator_stream/README.md).

Каждое условие стартует с одной и той же калибровкой, фиксированной W
и пустой памятью операторов. Вызовы `observe_operator_stream` получают
только очередной отрезок текста, флаг конца и длину окна. Синтетическая
разметка пар передаётся только в отдельное условие E. Сравнение с A
включает изменение учебного материала. Сравнение с E изолирует
самостоятельное связывание при одинаковых примерах.

| Условие | Обучение | Вопросов на seed |
|---|---|---:|
| A | Прежний набор из 40 размеченных пар | 28 |
| B | Непрерывный текст из 114 реплик, окно 8 | 116 |
| C | Те же фрагменты, окно 1 | 12 |
| D | Та же совокупность предложений с переставленными подтверждениями, окно 8 | 12 |
| E | 48 явно связанных пар из B в порядке завершения | 12 |

В A повторяются восемь проверочных вопросов и задаются 20 новых.
Остальные 88 ответов для `paired_A` взяты из прежнего B по фиксированным
SHA-256. В B все ответы свежие. Для сравнения C, D и E выделены
12 одинаковых вопросов, они уже входят в A и B. На каждом seed один
и тот же профиль коры 4 × 256, режим `induced` и самостоятельный выбор
из 50 257 токенов. Считается точная последовательность `[цвет, EOS]`.

Аудитор связывает время закрытия каждой реплики с исходным текстом,
заново устанавливает соответствия по предметам, проверяет пропущенные
и истёкшие следы, все изменения весов, прежние ответы, выбор вхождения
и восстановление состояния. В `links.csv` индексы начинаются с единицы,
задержка измеряется в высказываниях. Контролируется совпадение всех
обновлений и ответов B и E на общей выборке.

Отдельно проверяется устойчивость тех же 114 реплик к смене порядка.
Метрика здесь — совпадение связи с исходными номерами двух реплик.
Для учтённой связи с другой репликой того же цвета знак может остаться
верным. Поэтому ошибки знака и адреса считаются раздельно.
Стресс-тест запускает сенсорный код и память без коры и декодера.

### Эпизоды при перемешивании реплик

[Протокол и результаты](../reports/research/episodic_memory/README.md)
сопоставляют новые наблюдения со снимком `2b3864f`. Для каждого seed
71 и 83 сохраняются 114 исходных реплик и перестановки из `order.json`
предыдущего опыта. В каждой из 12 сцен есть четыре соответствия и одна
отвлекающая реплика. Дополнительные шесть позиций лежат вне этих сцен.
Номера исходных позиций нужны только для оценки. Текст подаётся частями
по 1–43 символа, границы событий вызовам Flat не сообщаются.

- A использует прежний поток с задержкой до восьми реплик. B накапливает
  эпизоды, C отключает пересмотр по другим предметам. На обычных текстах
  все три версии получают одни и те же фрагменты в одинаковом порядке.
- Для отдельной серии в начало предложений сцены добавлена общая
  характеристика места. В A вводная часть удаляется перед подачей.
  Это сравнение с дополнительной информацией у B. Отдельно проверяются
  неполное покрытие, повторяющиеся места и ложный контекст.
- `links.csv` разделяет совпадение обоих исходных номеров, ошибку
  знака и отсутствие эталона у отвлекающей реплики. `same_scene`
  сравнивает множества неупорядоченных пар позиций внутри сцен.
  Точная граница по времени при полной перестановке может отсутствовать.
- После замораживания таблицы десять условий на seed проходят по одним
  и тем же 16 вопросам в Flat. Оценивается точный ответ с EOS.
  Состояния коры, словаря и проектора сверяются до и после проверки.
  На дополнительных 16 перестановках работает только сенсорный вход
  и пластичность. Для проверки удержания каждая новая попытка начинается
  с общей таблицы, выученной на исходной последовательности.

Быстрый аудит запускается командой `python tools/probes/audit_episode.py`.
Проверка сенсорного кода, повтор перестановок и независимая генерация
выполняются последовательно через `tools/limited_run.py`. Команды, SHA-256,
трассы и ограничения интерпретации приведены в отчёте.

### Конкурирующие гипотезы при полном перемешивании без места

[Серия](../reports/research/predictive_reconstruction/README.md)
сравнивает прежний эпизодический вход A с предиктивным B. Внутри
сравнения фиксируются текст, нарезка, калибровка, проектор и вопросы.
Для каждого условия стартовая таблица пуста. Исходная перестановка
берётся из `random/B` предыдущего опыта по хешу. Номера пар остаются
в генераторе и аудите. Вызовам Flat передаётся только текст с обычной
пунктуацией и признак завершения единого потока.

| Условие | Реплик | Что меняется |
|---|---:|---|
| `old` | 114 | Полностью перемешанный исходный текст |
| `repeat` | 228 | Вторая копия того же текста и полная перестановка |
| `split` | 114 | Каждая история предмета делится между тремя предметами, по четыре пары на носителя |
| `more` | 210 | Сохраняется старая последовательность, 96 реплик о 12 дополнительных предметах перемешиваются с ней |
| `flip` | 210 | В 48 простых фактах о новых предметах меняются цвета |
| `broken` | 210 | Меняется один новый простой факт |

На обоих seed 71 и 83 выполнено обучение A и B по всем шести условиям.
В `old`, `split`, `more` обе памяти проходят 16 одинаковых вопросов Flat,
в `flip` те же вопросы заданы B. Отдельно проверяются другие порядки,
смена условных обозначений, удержание и пластичность без декодера.
Более длинные потоки в A проходят скользящее окно 128, в B все позиции
остаются доступны до закрытия. В `old` и `split` всё помещается в оба окна.

Знак оценивается по совпадению цвета описания и факта из исходной пары.
Подсчитываются правильные, ошибочные и неопределённые знаки. Адрес зачтён
только тогда, когда единственный допустимый кандидат совпал с исходной
позицией. Попадание эталона в множество кандидатов учитывается отдельно.
`witnesses.csv` даёт две полные биекции для одинакового старого входа.
Они дают противоположные знаки. `constraints.csv` и `learning.jsonl`
показывают изменение числа совместимых гипотез по мере проверки носителей.

`python tools/probes/audit_predictive.py` пересчитывает допустимые
гипотезы по числам цветовых исходов, затем проверяет обновления,
самостоятельные решения, EOS и откат. Сенсорная проверка и повторные
прогоны выполняются через `tools/limited_run.py` по командам из отчёта.

### Уточнения по исходным 114 репликам

[Сравнение и команды](../reports/research/active_clarification/README.md)
продолжают `old/B` при тех же BPE, проекциях, порядке и границах
фрагментов на seed 71 и 83. `passive` обязан воспроизвести прошлое
обучение и все решения без памяти. Активные варианты дополнительно
получают до одного бита на уточнение. Симулятор вычисляет совпадение
цветов по скрытым парам исходного учебного потока. Позиции пар, итоговые
цвета и ключи панели вопросов отсутствуют в интерфейсе ответа.

При лимите 10 сравниваются случайный выбор информативного разбиения,
проверки только по простому факту и выбор по ожидаемому снижению
энтропии с доступом к сравнению описаний. При лимите 11 проверяются
досрочная остановка, отказы, противоположный мир из `witnesses.csv` и
инверсия первого ответа. Режим с допуском одной ошибки проверяется при
лимите 15. Пределы и фактические расходы приводятся раздельно.
`silent` и `robust` без ошибки оценивают только память. Остальные восемь
условий проходят по 16 одинаковых свободных вопросов на каждую инициализацию.
Правильный ответ требует точного цвета и EOS. Во всех условиях, включая
противоположный мир, ключ свободных вопросов фиксирован.

`python tools/probes/audit_active.py` независимо строит множества
вариантов знаков, выводит разбиения из равенства наблюдаемых токенов,
проверяет выбор до обращения к симулятору и пересчитывает все ответы,
обновления и метрики. `clarification_sweep.py` проходит также по всем
допустимым мирам. Для каждого пути с честными ответами он порождает
по одной ошибке на каждой достижимой позиции и доводит изменившийся
диалог до остановки. Эти истории имеют общий источник и не являются
независимой выборкой речи. По ним измеряется стоимость поиска, отдельно
от точности нативной генерации.

### Проверка модели доверия

[Новая серия](../reports/research/source_trust/README.md) фиксирует
те же два входа по 114 реплик и три локальных идентификатора. Лимит
42 ответа общий для обоих вариантов. A использует `robust` и обращается
к собеседникам по очереди. B выбирает собеседника и вопрос совместно.
Каждая пара начинается с пустых таблиц. Калибровка и отказы включены
в расходы. Ходы 7 и 10 испорчены в `two`. В `invert` источник a всегда
меняет ответ на противоположный. Для этих двух условий обе таблицы
операторов проходят по 16 свободных вопросов на seed. Профили источников
в декодер не переносятся.

В `twin` источник a подтверждает обратные значения всех операторов,
сохраняя правильные ответы на проверки по фактам. В `collude` так
отвечают все. `clean`, `coin` и `silent` проверяют честные ответы,
случайные биты и отказы. В этих пяти режимах измеряется только обучение.
`audit_trust.py` независимо восстанавливает все кандидаты, вычисляет
байесовские веса через факториалы, проверяет приоритет, ответ, состояние
обеих таблиц, нативные решения и откат.

`trust_stress.py` выбирает по 16 дополнительных миров для каждого seed
и меняет роль источника между опытами. Сравнение включает голосование
трёх респондентов по каждому вопросу с ценой три хода. Единица оценки —
целая таблица из 12 знаков. Число ошибок и отказов от записи учитывается
отдельно. При проверке смены поведения переносится только профиль
источника, а целевой мир меняется в каждом сеансе. Сравнение с пустыми
профилями на тех же мирах отделяет эффект истории от работы в пределах
одного сеанса.

### Проверка зависимых источников

[Серия с общими ошибками](../reports/research/source_dependence/README.md)
сопоставляет четыре варианта на прежних 114 репликах. A повторяет
`trust` с пустыми профилями. U запрашивает у троих по 12 ответов
без внешнего канала. I и B получают те же 36 показаний и запрашивают
до трёх успешных внешних проверок. Весь диалог ограничен 42 ходами.
Только в B при ранжировании одна группа связанных источников имеет
вес одного независимого показания. Для выделения эффекта группировки
сравниваются I и B с проверкой полного равенства историй запросов.
Сопоставление A и B включает и изменение доступной информации.

`dependence_ab.py` сохраняет 28 сеансов обучения на seed. В пяти из
них проверяется нативная генерация с отключённой пластичностью.
Симулятор вычисляет ответы по скрытым учебным парам после получения
вопроса. Дополнительный канал отвечает на такие же бинарные сравнения.
В `compromised` инвертируются только внешние проверки. В `refused`
все три собеседника инвертируют значения операторов, а канал молчит.
Аудитор `audit_dependence.py` независимо пересчитывает запросы,
ответы, связность, веса, записи, точные выходы и откат.

`dependence_sweep.py` перебирает все 924 возможные таблицы показаний
для двух и трёх согласованных собеседников. Единица успеха здесь —
правильные 12 знаков. Ошибки и воздержания учитываются раздельно.
При проверке ложных связей первый источник и истинный мир фиксированы
внутри пары опытов. Второй либо отвечает независимо с той же частотой
шума, либо копирует первого. В опыте с переносом сохраняется
ошибочная таблица из `source_trust` и проверяется её чтение после
каждого сеанса. В этих трёх сериях декодер не запускается.

### Активные эксперименты с бинарной средой

[Серия контрфактических проверок](../reports/research/counterfactual/README.md)
сохраняет входы `source_dependence`, порядок и нарезку 114 реплик,
два seed и все 924 версии показаний. A использует 36 ответов и три
внешних сравнения. R и B опрашивают двух из трёх собеседников по
каждой из 12 позиций и могут провести до 15 экспериментов. R выбирает
случайные программы, B пересчитывает приоритет после каждого исхода.
Вместо совпадения двух фактов среда возвращает конечное состояние
переключателя после двух или трёх действий. Число действий, измерений
и ответов регистрируется раздельно. Дополнительные варианты ограничивают
измерения тремя либо исключают собеседников.

`counterfactual_ab.py` сравнивает A, R и B на шести условиях и переносит
таблицы одного условия в нативную свободную генерацию. В `poison` все
сообщают версию 4, в `abstain` версию 3. Обе меняют шесть знаков.
В `glitch` первое внешнее измерение перевёрнуто. В `missing` наблюдений
нет. В `spoof` сама среда последовательно реализует ложную версию 4.
`audit_counterfactual.py` восстанавливает каждый выбор из исходных
текстовых ограничений и сопоставляет с трассой, памятью и генерацией.

`counterfactual_sweep.py` разделяет две оси проверки. При фиксированной
истине для каждого из 924 сообщений сверяется исход прежнего A по
опубликованной таблице и запускаются R и B. Далее на всех 924 возможных
истинных словарях перебираются ветви наблюдений с нулём или одной
ошибкой. Для каждого словаря ошибка возможна в любой позиции,
достигнутой на пути без ошибок. Условные ветви проверяются исполнением
команд симулятора. Случаи с одинаковым префиксом разделяют уже
вычисленные шаги. Этот перебор проверяет выбор действий и исключение
гипотез. Отдельно проверяется чтение ранее испорченной памяти.
