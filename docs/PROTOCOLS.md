# Единые протоколы экспериментов, данных и проверки Ziwago

## 1. Корпуса и формат шардов

1. **Токенизатор фиксируется на весь прогон.** Для EN+RU large используется `runs/tokenizers/enru_16k`, 16 384 токена, EOS 16 383. Для старых англоязычных снимков — GPT-2 BPE в `data/gpt2`, 50 257 токенов, EOS 50 256. SHA-256 словаря и слияний сверяется с данными и снимком.
2. **Бинарный формат для массового обучения**: память-отображаемые (`mmap`) массивы `uint16` (`.bin` + `manifest.json` с SHA-256, языком, числом токенов, ID `EOS`, правилом сплита).
3. **Целевое разбиение** выполняется по группам документов. В архивном `clean_v3` обнаружены 57 из 2605 документов валидации с точным совпадением в трёх обучающих пулах. Помимо полной оценки приводить отдельно окна без таких совпадений. Этот контроль оставляет открытым вопрос семантических дубликатов.
4. **Языковая программа**:
   * Этап 1 (базовый тест связной речи): **EN** — `data/hf/tinystories/TinyStoriesV2-GPT4-{train,valid}.txt`.
   * Этап 2 (инструкции и диалог, EN+RU): `data/hf/dolly15k/databricks-dolly-15k.jsonl`, `data/hf/ultrachat200k/`, `data/hf/oasst2/paired_v19/{train,validation}_en_ru.jsonl`.

## 2. Метрики (единые для всех моделей и режимов)

| Группа | Обязательные поля |
|---|---|
| Языковое качество | `nll`, `ppl`, `top1`, `top5` (на *всех* токенах и отдельно на токенах со встреченной поддержкой) |
| Свободная речь | **Дословные** сгенерированные ответы (жадный или явный temperature/top-k с seed), причина остановки (`eos` / `limit` / `no_event`), доля уникальных токенов |
| Физика и спайки | `spike_rate` по зонам, `no_event_rate`, `atp_mean`, `ado_mean`, `ach`, `ne`, `da_phasic`, `dwell_ticks` |
| Производительность | `tok/s` (отдельно `pretrain`, `live_wake`, `sleep`, `save`), пик RAM (Job Object) и пик VRAM |
| Удержание знаний | Точность на `A` до обучения `B`, сразу после `B`, после сна (`SWR→SWS→REM`) и в контроле без сна при равном числе тиков |

## 3. Анти-театральные обязательные проверки

1. **Эквивалентность `Mode A ↔ Mode B`**: один и тот же тензор весов и вход; расхождение спайков и логитов между батчевым прогоном `[B, T]` и потоком по одному токену (`B=1`) должно быть `< 1e-4` (FP32).
2. **Причинное вмешательство в физику состояния**: фиксируем веса, меняем *ровно одну* величину (`ACh`, `NE`, `ATP/Ado`, `5-HT` или извлечённый след `CA3`) — обязателен измеримый сдвиг распределения/классификации/длины размышления (и возврат при откате).
3. **Анти-мешок-слов (порядок и роли)**: одинаковый набор слов в разном порядке ролей (*«Alice gave Bob a watch»* vs *«Bob gave Alice a watch»*) должен давать различимое внутреннее представление и противоположные предсказания.
4. **Локальная живая пластичность без BPTT**: в `Mode B` обучение нового факта идёт только через `eligibility` + `DA_phasic` + апикальную ошибку (autograd отключён) и реально меняет свободный ответ на вопрос.
5. **Консолидация сном**: `A → sleep(SWR+SWS+REM) → B → sleep` сравнивается с `A → wake_only → B → wake_only` при одинаковом числе тиков. Обязательно логировать `swr_replayed`, `sws_transferred`, `swr_skipped_reason`.

## 4. Формат снимка коннектома

* Снимок `.pt` с `weights_only=True` включает формат, конфигурацию, карту зон, веса, `ca3`, `dg_synapses`, `online_token_deltas`, сведения о сне, SHA токенизатора и историю метрик. Текущие мембраны и метаболизм между процессами не сохраняются. Новые снимки обучения содержат `window_cursor`.
* В `pretrain` задавать новый путь `--out`. Основной файл выбирается по быстрой валидации, `_last.pt` содержит последний шаг. Для новой стадии `--resume` берёт веса и при совпадении seed, SHA и длины окна продолжает перестановку без возвращения. Для снимков без курсора есть явный `--window-offset` в окнах. Миграция базовой V3 требует `--migrate-spike-only`. Для продолжения прерванного расписания использовать `--restart-state` с промежуточным `.train`, теми же аргументами расписания и новым выходным путём. Восстанавливаются AdamW, Python-управляемые генераторы Torch для химии и dropout, позиция в перестановке, шаг и веса. Выбор лучшего файла начинается с возобновлённого отрезка.
* Быстрая оценка распределяет 96 окон по всему файлу. В `evaluate_connectome(max_batches=None)` при шаге, равном длине окна, остаток обрабатывается отдельным батчем. Проверять `val_tokens == len(val.bin в токенах) - 1`. Учебный этап регистрирует размер неиспользованного хвоста и SHA обоих шардов.
* [Перенос](../tools/connectome_transfer.py) проверяется с пустым CA3 и без строк воспроизведения. После SWS физически выгружаются только корковые параметры. Сравниваются жадная генерация с EOS, первый ошибочный токен, перефразировка, соседний факт и абляция B. `--evolve-encoding` меняет метаболизм при записи. `--paired-replay` регистрирует второй пресинаптический растр с другой динамикой, сохраняя один шаг пластичности на цель. Число дополнительных тиков пишется в `peer_ticks`. В обоих случаях отдельно проверяется генерация при фиксированном и меняющемся состоянии.
* [Проверка ёмкости](../tools/connectome_capacity.py) берёт первые 12 подходящих коротких русских QA из train в порядке файла. Сравниваются одинаковые записи DG с двумя бюджетами SWS. Это воспроизведение изученного. Для оценки обобщения требуются другие вопросы.
* Отсутствие зависимости от жёстко заданного `3 × 8192 × V` дендритного банка.

## 5. Единый интерфейс запуска

```powershell
# Подготовка бинарных uint16 шардов (EN / EN+RU)
python -m ziwago prepare --corpus tinystories --max-tokens 20000000 --out runs/connectome_data/tinystories_en

# Формирование спайкового коннектома на GPU (Mode A)
python tools/limited_run.py --ram-pct 50 --cpu-pct 60 --log runs/pretrain.log -- python -m ziwago pretrain --data runs/connectome_data/tinystories_en --out runs/connectome/ts_pilot.pt

# Живая сессия: обучение новому факту, сон, физические пробы и диалог (Mode B)
python -m ziwago live --checkpoint runs/connectome/ts_pilot.pt --fact "In the lab, protocol X now uses red vials." --question "Which vials does protocol X use?"

# Анти-театральные пробы и генерация
python -m ziwago probe --checkpoint runs/connectome/ts_pilot.pt
python -m ziwago chat --checkpoint runs/connectome/ts_pilot.pt --prompt "Once upon a time"
```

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

Для начального воспроизводимого контроля **нативного** `SpikingConnectome`
(не legacy Flat/Mesh/SLL 16×1024):

```bash
python tools/connectome_handoff_probe.py --seed 17 --steps 8 --out handoff.json
```

Синтетический токенный fixture без внешних данных: внешний AdamW с суррогатными
градиентами, сериализация, новая конструкция с другим RNG seed, маршруты
фиксированной и эволюционирующей химии, сброс состояния, живая DG-адаптация и
удержание. Не является тестом связной речи. `--checkpoint ... --steps 0`
позволяет отдельно прогнать совместимый native checkpoint без его перезаписи.

Для legacy SLL существует самостоятельный кандидат внешнего обучения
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

The experimental Connectome laboratory is not a replacement for the existing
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
