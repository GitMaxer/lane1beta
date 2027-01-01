# Проект общего контракта интеграции и границы текущих механизмов

**Статус DESIGN**, дополнение к `INTEGRATION_PLAN_RU.md`. Это не готовый API production, не новый permission service, не изменение форматов checkpoint. Основание: общий `multidimensional` f8f9b593, Purple P58–P70 как конкретные отдельные experiments. Цель: чтобы механизм, выигравший локальный тест, можно было подключать без двойного кодирования, подмены знаний и нестабильности старой физиологии.

## 1. Не один адрес и не один хеш

| Сущность | Что идентифицирует | Что не идентифицирует / не разрешает |
|---|---|---|
| `EvidenceIdentity` | Точные исходные байты, ordered BPE IDs и positions, raw source revision; exact replay idempotency | Не уникальное физическое событие, не semantic equivalence, не authorization |
| `ObservedOccurrence` | Конкретное наблюдаемое событие, raw source scope, event sequence/epoch, selected source literal/span и порядок | Нельзя вывести из совпавшего digest/cosine; одинаковый evidence у двух событий законен |
| `NativeAuthority` | Текущая native owner identity, фактически выбранный source object, целостный source/fact/row/epoch/lease/edge, one-use по действующему native API; привязка к actual tick/phase | Не реконструировать из старых receipts, внешнего fixture event, target или confidence. Не предоставлять новую authority teacher rowless stock только из последующей записи факта |
| `PhysicalAnchor` | Существующий native BPE/SDR q, role/trace, настоящая downstream observation, parent state | Не доказательство смыслового различия или равенства, не authority (P56 exact commutative alias, P58 same q) |
| `SemanticFacet` | Identity/role/attribute/direction/context при установленном lawful scope; возможны неизвестные type/factor | Не использовать label из ожидаемого ответа, не подменять physical source, не слить независимые occurrence |
| `LearnedFact` | Приобретённый факт только после native physical learning & independent free retrieval panel, исходные source/edge/row/witness lineage | Наблюдение / регистрация / teacher target / высокий score не сами по себе приобретённая память |

У каждого объекта своя версия и срок жизни. Хеши служат проверкой целостности; не замена object identity / actual permissions. `CurrentScope` использует существующие `LiteralOccurrence`, `Registry`, `PilotScope`, `ReadLease`, `FactReadScope`, а не внешний уровень, который выдаёт свои фиктивные токены. Проверять повторно у native owner до commit и после долгого чтения. Fixture authority из P58/P63/P64 допустима только внутри их одноразового detached owner, не перенос в Flat.

## 2. Предлагаемые входы/выходы (псевдосхема)

```text
Observe(raw, actual_event, actual_clock, native_source_object)
  -> ImmutableOccurrence(source_revision, exact_ordered_ids, ordered spans,
                         evidence_hash, occurrence_id, owner_epoch)
  : read-only; exact duplicate evidence does not erase repeated lexical content

Stage(current_scope, occurrence, stock_owner)
  -> PendingRegistration(opaque(current_scope), old_owner_digest,
                         staged_native_rows, delta_usage, row_lineage,
                         existing_physical_anchor_hash)
  : owner untouched until commit; pending row cannot issue native read

InspectPending(current_scope, stage, protected_observed_queries)
  -> ImpactReport(scope-valid?, touched-support, old/new scoped selection,
                  actual multirow rank/margins, score drift, count/cost)
  : report-only; invalid scope refused; benign score drift not new authorization

Commit(current_scope, stage, actual_registered_event)
  -> NativeRowReceipt(actual owner/row/epoch, committed usage, one-use stage id)
  : current authority revalidate, atomic native state+ledger, exact rollback

EditRole(current_scope, native_row_receipt, role_frame, observed_role_span)
  -> NewRoleFrame(version+1, current evidence witness, exact aggregate,
                  unchanged other stored lanes, native read parity receipt)
  : optional packed representation; no fixture edit ticket in live owner

ReadActual(current_scope, observed cue, native event stream)
  -> ActualReadReceipt(owner, row/fact/lease?, observed edge and prefix?,
                       q/mix/codec/spike/read clocks, full score digest)
  : no target; eventless and unassessed separately; do not award knowledge on score

TeacherObserve(actual_teacher_scope, actual_event_receipt, native_read, stock_W)
  -> TeacherCreditReceipt(actual teacher position, source/owner/phase/stamp,
                          read/score/error, W before/after, actual dose)
  : stock teacher route unchanged if experiment not authorized; observational only

ProposeCredit(teacher_receipt, current_experimental_scope, protected_A)
  -> Proposal or refused reason
  : require independent acquired A, current native source/fact/teacher authority,
    actual phase dose & old anchor protected; all genuine rivals, no free target

FreeRead(current_scope, prefix observed in same call, physical history, native cap)
  -> native actual content / genuine EOS / unavailable; report permission separately
  : no direct output override, no extra beyond native retry cap, no stateless fact lookup
```

This is a sequence of checks, not a second language engine. Only existing native physical pathway produces spikes/decisions. An external program may observe or propose a candidate within a strictly bounded, qualified experiment, not select output. Absence of observed source/fact/teacher permission is `UNASSESSED/REFUSED` for new experimental action, distinct from original stock legitimate rowless teacher training and native fallback behavior. Never change stock semantics by inadvertently making all legitimate rowless training illegal.

## 3. Mechanism integration increments and concrete known code

### I-A. Registration closure and relevance protection (P58/P64/P67)

1. `purple_hdvsa_occurrence_registration_v58/registration.py` uses actual native component `LiteralOccurrence`, `PilotScope`, `ReadoutBanks._imprint_ca3_pole`, `ReadLease` via `Session`. Move into a **narrow temporary experiment adapter** only when source identity is authentically observed by `Flat`/current native hook, with row/owner/fact boundary tested. Do not copy fixture `declare()` or caller-created scope authority into runtime. Use exact source byte/BPE validation and occurrence/evidence distinction; current role unknown allowed as observation, no authority.
2. `purple_hdvsa_pending_usage_v64/pending.py:Registrar` stages actual writer, tracks .25 delta per physical source active column, explicit commit/cancel and stale refusal. `authorize=True` is fixture; replacing with real current event-bound scope is a necessary new implementation, not a boolean flag in live code. Ensure whole-owner state includes O(1) lineage, counters, W, RNG, caches and physical clock; P64 Bank lacks these. Reject no-op duplicate without changing usage.
3. `purple_hdvsa_multirow_collateral_v67/impact.py` separates actual old rank/usage-only/competition-only/full append. Keep report-only. P67 bare uniqueness veto rejects 14/26 valid source occurrences, despite exact scoped old rows72/72. Bare global score competition and scoped identity are **distinct**; no freeze or uniqueness veto as default. Additional role-conditioned normalized view is hypothesis, not a substitute for shared current IDF without new learning/cost evidence.
4. First qualifying Flat experiment: pre-register stock/common exact acquisition A; freeze physical learning and compare native zero-tick pending stage/authorized committed registry change with held old known-source full scores, old free learned content and natural EOS, full owner hash/counters, unknown sources, matching sham append (same number/usage mass and disjoint support). Include both scoped and unrestricted full-bank reads with actual current source. No qualified old A → no claim retention. No blanket prohibition of legitimate independent source registration.

### I-B. Exact memory mechanics (P63 and P65)

`purple_packed_role_lifecycle_v63/lifecycle.py:RoleFrame` uses fixed native bind/unbind, bitmaps and bounded integer aggregate, exact score identity; scope fixture still missing live source proof. Conditions: four 2048D native slots; all native scores and signed-zero read bytes exact, no wider claim. Replace **only serialized or temporary experiment role frame storage** before considering a live storage optimization. Preserve version/role/source and native basis independent of representation; test legacy dense→packed→dense, all source/role edits, invalid/foreign/stale/replayed or overlapping changes and exact rollback. Include whole component map overhead, temporary copy peak, complete lifecycle wall/cost and native checkpoint roundtrip. P65 supports fixed signed map for flat typed role routing, not VTB replacement at fixed D64. Variable×variable relation binding may be later opt-in candidate only after source geometry differentiates operands. Never let a new operator hide an exact upstream source alias.

### I-C. Actual teacher/read thermodynamics, not target hacks (P59/P66/P68)

`purple_teacher_receipts_v59/capture.py:Recorder` instrumented genuine native `_update_projector` and `_PREDICTIONS` with actual read/full scores/pre/post W, all 48 exact replay. Same train waveform/40 free comparisons exact; post-owner full digest differed. Strict gate remains failed; no adoption of hook as live default. To localize, next independent **prospective** pair must save post-owner component bytes and RNG + metadata separately (before normalizing anything), actual wall timestamp metadata and comparator scope. Whole digest difference retained; don't normalize away genuine causal component divergence.

`purple_adaptive_global_credit_v66` detached equal-dose counterfactual on observed pre-W/actual read shows global margin can improve while next lexical rival worsens; all48 candidate live admissions refused (rowless stock route, selected source/fact unavailable). No true acquired A in P59, therefore no retention claim from earlier teacher read anchors. `purple_crossed_teacher_read_v68` same-shape diagonal verified; repeated canonical Ada/giver group, ONSET score rises but EOS outruns and worst full-vocab margin drops; W vs read crosses separate algebraic effects, do not imply causal biological manipulation. Follow-up **predeclared** dual/multi-rival feasibility only; no angle sweeps or target in free route. Then native factorial design with genuinely qualified independent A and B cohorts before any credit changes. Preserve ordinary stock teacher eligibility; new experimental grant requires actual current selected native source/fact/row/epoch.

### I-D. Dendritic branch zoning and timing bridge (M03/M15/M20)

Current pin inspected actual `ziwago/core/dendrite.py:DendriticTree.__init__` and `step`; `ziwago/cortex/column.py` creates seven branches (`n_branch=7`) and calls `dendrite.step(x_ff, pyr_s, apical_potential=self.pyr.v_a, dt=dt)`. Actual model has `mask[D]` random branch assignment, `w_syn[K,D]` masked by it, shared inputs + single lower-triangle cascade `tanh(raw_branch_in) @ w_branch_cascade.T`, then per-neuron `alpha[N,K]`, apical `w_apical_gate[N,K]` threshold, BAC-local plateau and soma integration. **Seven nonlinear branch channels ≠ seven sequential deep layers or seven semantic types.** `enable_deep_7level` names an existing computational mechanism, not proof identity/role/attribute zones. There is real wiring and local FEP/STDP; do not overwrite branch credit timing (`branch_evidence=(act,on)` in historical replay) or confuse new local gating variation with native learned semantics. Common W35/39 concern exact historical credit/precision, separate from functional type assignment.

Prospective zone hypothesis: reserve **same fixed K7 and total incoming coordinate/weight budget**, use independently identifiable role/identity/context/temporal subspaces only if actual source tracing demonstrates separable factor inputs. Controlled initialization with exact same branch fan-in and norm distribution: stock random vs typed vs matched deranged; role/context source preserved, no gold label or phase shortcut. Observe `raw_branch_in`, `branch_v`, plateau masks, `_last_branch_act`, soma output, actual `x_ff` if available. If constructed factor vectors feed real component directly, label native component rather than whole cortical event. Inspect first loss after cascade/plateau/soma and compare physical availability vs correct content. Actual role-independent factor assignments after source gate may be useful; no automatic mask repartition of an acquired checkpoint. Neuromodulation acts via physical threshold/local learning, not choosing text; biological research (spiking/hippocampal role binding, phase patterns, semantic pointer context) motivates controls, not evidence that Ziwago is a real brain. Native later experiment only after source→read and independent acquisition. Keep `neuromorphe` implementation separate post-stability.

## 4. Invariant matrix for combined experimental integration

| Failure class | Expected response | Evidence needed |
|---|---|---|
| Identical evidence copies, same occurrence | idempotent no write | exact before/after rows, ledger, source and full score if state unchanged |
| Identical evidence bytes, different observed event | independent event authority; same physical anchor allowed, no merge by digest alone | actual event/epoch/scope, unordered register vs ordered semantics test |
| Source mutated/revoked during pending stage or read | refuse commit/experimental read, no partial write | live current owner and source/lease/row, exact restore |
| Wrong/stale/foreign prepared role or packed snapshot | refuse before native write | actual independent current source grant; validated frame and operator version |
| Old full scores move with same rows | localize usage-only, composition-only, read and W; no hidden regression | existing scoped and unrestricted read, acquired A free behavior, control mass and support |
| Missing event or exhausted native cap | unavailable (not EOS); no extra tick or forced output | real preceding event same call/source/observed prefix and cap accounting |
| Current teacher stock rowless event | stock unchanged; experimental candidate not admitted until actual qualified scope | real selected source/fact/row, actual writer/phase, no future-record retrospective permit |
| Reordered/overlapping/unknown input type | preserve `EvidenceIdentity`, refuse unqualified factor action | raw byte/ordered source and actual authorized role; no Unicode normalization identity collapse |
| Global target winning but old acquired panel lost | candidate fails | independent held old/new exact and true EOS plus unknown false-output count |
| Lower memory or positive local margin alone | candidate remains component/diagnostic | full native exact default off, actual qualified function, lifecycle cost and independent replication |

All operational changes initially off by default, research-only in Purple. On a combined pilot do independent single-component ablations first; then **registration scope × packed storage** same authority and identical physical anchor, **source × phase** only after genuine acquired A qualification. Include joint source/fact/row verification with actual native edge and event; any unqualified component halts *candidate* integration, not the existing stock organism. Never move wholesale `multidimensional` into Purple; import only exact audited missing research paths or refer by immutable pin, verify main/common heads at publication. Every subsequent package shall cite its exact dependency version and why it is not duplicate of the latest common implementation.
