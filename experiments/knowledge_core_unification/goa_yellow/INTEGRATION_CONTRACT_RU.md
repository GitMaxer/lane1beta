# GOA-YELLOW · контракт интеграции с HKB Ultimate, Orange и RACR

Это согласовательный интерфейс исследовательской ветки, **не разрешение на включение нативного readout**. HKB Ultimate остаётся единственной системой хранения фактов. GOA не имеет собственной глобальной геометрии, долговременной памяти фактов или нейронной пластичности.

## 1. Вход: актуальный срез и явная задача

| Поле | Источник истины | Правило |
|---|---|---|
| Map / owner / generation / scope version | HKB | Точный текущий immutable Map; digest сам по себе не epoch и не источник физического события. |
| Полный caller-authorized каталог Laws | Внешний владелец деклараций | Все актуальные релевантные конкуренты и fit pins. Hash связывает содержимое, не доказывает глобальную полноту или эмпирическую валидность. |
| 64D cue / active zones / bounded candidates | Orange / существующий owner | Не изменять глобальную геометрию, не выводить identity по близости. Допускаются неоднозначность и отказ. |
| Явный эпистемический intent | Вызывающий механизм | Наблюдаемый факт/условная композиция/рекурсия/совместимость/гипотеза/вопрос о недостающем свидетельстве различны. |
| Work cap / resource hint | Owner / caller | Logical work отдельно от ATP/ADO и тиков. ResourceHint не является измеренной физиологией. |

Пример публичного входа: cognitive_menu.dispatch с подходящим intent. См. integration_demo_v2.py. Не используйте закрытые helper-функции как внешние токены полномочий.

## 2. Выход GOA

- **ObservationIntent** — полный current typed slot и inventory competing laws, но не логическая уникальность.
- **RelationIntent / NestedIntent** — фактическое наблюдение или условный вывод по явно заданным правилам. Независимая полнота каталога и текущие proof leaves обязательны при квалификации; вывод не записывается в HKB.
- **RecursiveIntent** — строго положительный least fixed point или узко квалифицированная typed regular grammar. Все ground witnesses имеют основание (rank), цикл без ground факта не доказывает себя. Static portfolio выбирает допустимую грамматику; обучаемый метаконтроллер пока не доказал прирост.
- **NestedSourceIntent / SourceBatchIntent** — условные диагностики исключения fit/head source groups, включая отрицательные статусы. Не эквивалент empirical independent support HKB.
- **NavigationIntent** — alternatives, conflict, incomplete, invariant_over_selected; ни один не доказывает реальную identity без независимого источника.
- **GraphIntent / CardinalityIntent / MaximalTopologyIntent / SourceDiverseIntent / PropositionDiverseIntent** — совместимость по текущему локальному classifier, не истинность. Structural interval optimum только равные независимо проверенные границы. Maximal locally verified list не равен complete, пока независимая traversal не закрыта. k-plex/QC — только hypotheses.
- **Evidence obligations** — запрос необходимого внешнего наблюдения, не созданное знание. Только внешний процесс может подтвердить наблюдение и записать его в HKB.

Во всех режимах CognitiveResult.execution_permitted=false. Если бюджет исчерпан, данных нет, обнаружена коллизия или устарело состояние, не подменять отсутствие ответа уверенным фактом.

## 3. Логический результат → геометрический handoff

Существуют отдельные типизированные DAGEnvelope и RecursiveEnvelope, с собственными проверками current proof/catalog. Не приводить типы друг к другу. Передать неизменённый 64D cue, точный current snapshot, явный выбранный объект, остальные альтернативы, порядок law children и отдельно actual observed guards, distinct source receipts, occurrence references, role names и rank. Logical witness order не равен времени физического события. Repeated leaf occurrence может ссылаться на один actual distinct receipt, но не имитирует второе независимое наблюдение.

## 4. Обязательные внешние producer контракты

1. **HKB Fact/Observation/Frame → exact acquired native Page/Event**: внешний независимый producer на момент приобретения источника. Привязка actual HKB fact/group/context/version, typed stock RoleAddress, Page key/revision/source/event, HKB↔physical identity receipt. Сам literal teaching key/h64 match не даёт такой привязки. Без producer GOA не может самостоятельно её изготовить.
2. **Live monotonic owner cut**: точные current Map object, native owner/bank/clock incarnation objects, generation, scope, bank ревизии, chemistry/cortex tick, epoch. Content hash Map не защищает ABA. Exclusive paused capture и однократное потребление; повтор или подмена отказ.
3. **Actual local observation**: физическая роль, zone, actual delivery/dose, spike, own Mesh, ATP/ADO and Event identity. Простой delivery не равен Event. Legacy stock recovery утерял 216/384 Event/frame rows в проверенном fixture, supported full-window flag даёт полное покрытие, но меняет computation; нельзя использовать его как прозрачную диагностику. Read-only sidecar наблюдает all384 actual delivery rows и подтверждает ровно168 genuine existing Event objects,216 missing остаются missing. Production association должна требовать actual Event, а не реконструкцию.
4. **Law authority**: внешняя эмпирическая квалификация применяемой декларации и источников остаётся отдельно от математической условной корректности GOA.
5. **Blue/RACR controlled execution**: только после независимой собственной проверки текущего source/cut/law/role contract, физический budget и реальные event prerequisites, без обхода штатного gate.

Scoped stock fixture подтверждает preflight read-only noninterference и exact actual Page/Event/role transport; синтетическая ассоциация с HKB label не является production binding. На текущих реальных stock fixture неправильный источник и matched читались в разных zones; **0 dose-comparable wrong-source causal comparisons**. Longer stock read emits tokens even zero observe, no natural EOS. Семантический эффект не квалифицирован.

## 5. Gate для интегратора

1. Скопировать только необходимый detached оператор/контракт и его тесты; не blanket merge всех экспериментов.
2. Сверить exact current HKB source pin, pinned classifier contract, existing Orange 64D interface и stock runtime.
3. Run focused actual HKB regression, adversarial stale/tamper/complete-closure tests; no false positives, all refused denominators retained.
4. Выбрать режим с доказанной областью преимущества: graph-absent topology, narrow/regular exact grammar, fused source tables, explicit long same-call batches. Для graph-sunk or small workloads keep strongest existing static controls. Learnable route stays opt-in research until strict held gain.
5. Запустить actual stock read-only tests under CPU runtime, ensure full raw and separate diagnostic differences reported. Ни одно изменение causal physiology не квалифицируется только ростом activity.
6. Независимо реализовать обязательный production source/event/cut/law join. Затем require actual, dose-matched, source-qualified native A/B with sham, eventful delivery, full native response and natural EOS before proposing execution. Until all pass, keep default-off.

Reference current API: [manifest](INTEGRATION_MANIFEST.json), [demo](integration_demo_v2.py), [all reports](README.md).

### GY15 mandatory LIVE migration
Upstream Orange N13/N14 demonstrates Event input source stamp can differ from actual selected acquisition record. Both nested and recursive external adapters require separate original selected-acquisition lane receipt and independent authenticator, including exact actual selected record/frame/tick/zone/current external owner/cut; generic source/authentication callback alone is insufficient. Old selected Page must refuse before generic auth even if the new stamp looks correct. Read [migration](LIVE_SELECTED_LANE_MIGRATION_RU.md) and [upstream report](UPSTREAM_FINAL_CONTRACT_REPORT_RU.md). Fixture compatibility is explicitly fixture-only, not production admission. Existing diagnostic DAGCut is not production authorization.

### GY17: альтернативы, вопросы и проверка нового внешнего знания

- `LogicalReuseIntent`: явно выбранная оптимизация авторизации полного каталога на один вызов. Независимая финальная проверка использует оригинальные декларации и current pin. Никакой reusable authority не выдаётся.
- `LogicalAlternativesIntent`: полный independently replayed внешний candidate batch, затем отдельная квалификация для каждого кандидата. При совпадении всех положительных ответов результат только условный `invariant_conditional_over_selected`; не identity, не глобальная полнота; missing/conflict/refusal лишают права на инвариант.
- `ClarificationIntent`: разрешённый вызывающим кодом перечень typed вопросов; план оптимизирует максимальный остаток кандидатов после возможного ответа. Отсутствие знания/источника, противоречие и unanswered не исключают кандидата. Не задаёт внешних вопросов.
- `repair_followup.followup`: externally revised actual Map, independently checked old plan and fresh current complete closure. Новый источник того же спорного значения не выбирает ветку; actual singleton или новая явно заданная условная гипотеза может продвинуть план. Drift требует повторной оценки.
- `source_refresh.SourceRefreshVerifier`: внешняя новая acquisition ↔ current HKB commit. Retain existing fact или append corroborating row — разные случаи. Не повышает автоматически независимость источника, не меняет HKB.
- `relaxed_cover_interval.qualified_relaxed_interval`: opt-in upper certificate weighted true-twin independent cover; hard constraints relax только upper, actual lower отдельно проверен. Не замена сильному дешёвому контролю на малом бюджете.

### GY18: общий каталог, current revision и нативные границы

- LogicalAlternativesIntent с explicit shared_sequential/shared_fair: один trusted current caller-complete catalog и predicate dependency walk на выбранный batch. Все actuality/endpoint/witness/source certificates независимы для каждого субъекта; не общий fact/proof cache. No learned selector.
- GraphIntent kplex_interval/quasiclique_interval, solver direct_cover или weighted_cover: current actual HKB binding + independently verified complete local view; full pooled budget, отдельно audited lower/upper. Равный interval доказывает только local combinatorial optimum. Все relaxed witnesses — hypotheses; никаких новых фактов.
- nested_revision_verify: process-local opaque bounded prior closure handle; свежие current witness/source receipts, полный независимый оригинальный law catalog, все demanded slots (включая пустые) проверяются вновь. Изменения значений инвалидируют зависимые компоненты, новый topology перечитывается. Cold capture/changed catalog may cost more; no cross-process authority.
- source_durability: read-only проверка externally held durable correlation ledger; reserve → actual original capture → external authoritative HKB commit → authenticated publication, consumed/revoked terminal. Не считать отсутствие receipt отсутствием физического/авторитетного действия; quarantine и explicit authenticated recovery не означают rollback. Production owner обязан обеспечить внешний atomic monotone cut и durable cross-verifier consumption.
- Для current stock preflight установлен cheap maximum stock capacity 4096, lower caller limit allowed. При замене chemistry/cortex component даже с тем же тиком, capacity or revision drift during external callback — fail closed. Native inventory scans remain external unmetered logical cost; separate from graph budget and never assume ATP savings. Archived Event.key collisions across owners are negative metadata only, not current source admission.
- [Общая smoke-проверка](integration_demo_v3.py) — 36 примеров actual pinned HKB synthetic fixtures, no GOA firing/writes.

Current HKBReadBinding accepted only if exact process-local issued object from actual pinned upstream function/source; equal metadata copies and wrong source SHA fail closed. Weak registry holds no HKB facts or durable authority and does not protect against arbitrary code execution. Rebind legitimate actual upstream API; do not serialize authority objects.

### GY19: условные альтернативы и рекуррентные уточнения

- FocusTopKIntent: указанный caller current closed functional conflict, distinct focal object alternatives. Максимальная величина совместимого набора строк / минимальное число исключённых строк — **комбинаторная** цель, не доказательство истинности или независимости. Полный rank требует квалификации всех релевантных альтернатив, partial помечен отдельно.
- GraphIntent relaxed interval with hard_cover/disjoint_cover: hard bundle clique constraints and positive independent classes (disjoint residual variant cannot overlap accounted hard rows); actual lower independently audited. Tight gap may cost more or lower actual witness quality; no blanket selection.
- HypothesisRefinementIntent: declared complete direct observed-path menu, exact current raw path and ordered source receipts, observed inactive/functional conflict vs missing/unknown. Prior schedule only hint, each current result independently qualifies, no stale evidence and no aggregate until complete menu. Current greedy strong; prior-cost positive only wide initial census regime, negative transfer.
- ClarificationSequenceIntent: explicit intermediate depth offers, same-call current navigation and immutable menu preparation reused; final independent current slot/tree replay every stage. On corrupt/stale authorization discard old stages; on budget defer retain previously qualified current stages. Not a substitute for one-shot if requested only final. Followup via navigation_clarification_followup external response one-use, actual current asked partition independently replayed before narrowing; source-only or missing/unobserved cannot establish identity.

### GY20: перенос и новые явные диагностические режимы

- SourceCutsIntent — полный current nested source provenance *в пределах заявленной диагностической семантики*, inclusion-minimal bounded source exclusion cuts. Независимый повторный actual HKB check каждого cut/immediate subsets; не физическое удаление, не empirical independence. Refusal/unknown/absent не отрицание.
- MultiRoleReadIntent — общий полный independently replayed external 64D selected batch в одном точно pinned context; каждый role/source/object filter имеет свой current slot сертификат. Omitted partial roles явные; ни один invariant не доказывает identity. Strong already-combined stock pipeline parity.
- FocusSourceTopKIntent — distinct (focal object, exact source-label set), structural cardinality and minimum excluded rows under exact compatibility. Complete bounded rank vs partial separate; не factual confidence.
- EvidenceSequenceIntent — intermediate requested stages only, source table must be independently complete current with all negative statuses before reuse, each fresh full actual slot/source witness + final frontier replay; final-only stronger one-shot.
- Native inventory quote: optional max_page_references conservatively bounds stock public getter full tuple materialization within one owned preflight pass (capacity × exact pinned call upper, three roles; selected receipts separately counted). Excludes arbitrary external callbacks, CPU sorting/hash, ATP/ticks; requalification passes separate. Same source/owner/cut gate still required.
- Upstream original authored U16 transfer validates exact direct HKB semantics vs explicitly broader conditional closure. Refer to U16_TRANSFER_AUDIT_RU.md, U16_SOURCE_TRANSFER_AUDIT_RU.md, UPSTREAM_GRAPH_PIPELINE_REPORT.md; intentional observed fact/conditional set differences not hidden. Actual source group label and compatibility are not independent empirical authority.

### GY21: fast explicit path, recursive cuts, multi-context comparison

- Optional fast_menu.dispatch preserves exact existing cognitive_menu.RelationIntent/hkb_visible and ObservationIntent handlers, public class identity/module strings and resource fingerprints. Other explicit requests lazy-delegate to full menu; no default behavioral change. Direct HKB wrapper still cheapest for users already holding the explicit low-level call. Import costs are distinct from logical work/ATP.
- RecursiveSourceCutsIntent explicitly bounded positive recursive source diagnostic; symbolic full minimal footprint antichain, exhaustive or counterexample-guided bounded minimal cuts. Implicit complete cut family does NOT imply full footprint materialization. Strict target-head seed exclusion diagnostic only; actual observed target remains actual HKB observation. Fixed-fit exact admitted left/right regular mask reachability optional, negative closure and ranked current witness independently checked, no unsupported grammar fallback claim.
- ContextReadIntent independently validates each explicitly pinned scope and identically filtered named subject/role. Groups-only preserves exact per-context current EdgeRefs/status/value and source signatures once; independent complete partition check. Pair expansion only explicit and charged with separate actual replay. Full pairs strongest when all pairs requested; no cross-context truth, source independence, identity or time ordering.
- Orange actual geometric APIs and stock carrier still separate from U16 entity lineage. See UPSTREAM_NAVIGATION_CONFORMANCE_RU.md: current typed owner/Map/context/role mapping and actual externally supplied 64D candidate vector/zone/completeness require an independent cross-team producer; do not fabricate 64D from distance/facet or Page label. Source association stronger and separate.

### GY22: lightweight lawless path, hard stock ABI and finite learner-fit consistency

- fast_menu.dispatch also accepts explicit strict_path with exact empty tuple of laws, using unchanged single FAST path and original pooled Stage/Mode charge, legacy type/module/pickle identities preserved. Unsupported/nonempty law menus lazy full fallback. No algorithm/logical work change or default change.
- Optional standalone read_headless_nonfunctional_rule_audit for a **caller explicitly omits intermediate observed receipt**, exact actual current pinned empty nonfunctional unfiltered head, single declared Law, budget>=92. Original strict independent path result only; unsupported/low cap/nonempty/invalid refused, no automatic dispatch.
- law_fit_audit.audit_path_fit: external supplied exact scope FactID census + specified train/validation chart names/roles, independent current digest and finite unbound-support replay. Fit source inventory exact; bound training reads dependent not new empirical confirmation. Learner issuance, ranking authenticity, original panel identity, and empirical authority remain false. U16 Selection/LawRecord/caller law catalog alone insufficient to remove fit/source metadata or grant independence; external owner credential must bind original parameters, manifest, proof, ranking and current lifecycle. Keep math closure separate.
- Optional hard max_page_references is valid only current reviewed stock source/executable call graph. NativeInventoryABI verifies exact stock source bytes and loaded current count-bearing functions, exact stock class/view and cheap inventory shape. Changed ABI fails closed; no-cap diagnostic estimate not hard guarantee. Callback/CPU/ATP/ticks still separate, no arbitrary Python security claim.
- Integration profile report and exact GY21 snapshot inventory: source-only temporary profile smoke, not a proof all dynamic imports loaded or complete merge. Fast restricted two explicit modes deliberately lack full lazy fallback and legacy serialization path; full public set separate. Re-generate exact inventory on target tree, don't vendor research raw files or fallback snapshot aliases.

### GY23: controlled actual source fixture and external locality

- Exact controlled FIXTURE prospective source producer exists as optional actual CPU experiment (STOCK_SOURCE_CORRELATION_REPORT_RU.md): preregister synthetic typed source token before native ordinary teaching; observe actual original Event-linked delivered frame and selected stock acquisition at commit, external current HKB fixture Fact.commit under same token, strict current source correlation, actual typed stock preflight. No retrospective Page stamp repair.
- Same-owner two-source fixture (STOCK_MULTI_SOURCE_CORRELATION_REPORT_RU.md): two distinct actual source event/page/group tokens and current HKB commits; first original correlation at historical generation cannot be repinned. Independently exact-current requalification from original capture, unchanged actual current Fact, current Page/event and owner cut, new separate external fixture receipt. Actual nested conditional law replay and ordered six role lanes. All execution/write/production flags false.
- Both selected lanes were actual source-fallback relation×context tile0 **dose0**, not causal selected-lane stimulation or successful semantic readout. Original Event actual energy/observed delivery/spikes/Mesh separate. tiny_core internal fixed physiology19 means distinct owner incarnations, not independent physiology. No genuine old-selected positive case in locked panels; detached old-lane substitution refused. Do not promote label/fixture provenance to LIVE.
- External original U16 scale audit independently verifies all actual lookup keys/returned rows within local query footprint, no global fact iteration/dump/hash/Map construction inside audited GOA reads. Actual static/reuse closure policy external transfer same exact semantics, only one logical unit saved per completed simple flat author query, no universal activation. Exact profile inventories are pinned source snapshots not blanket merge.

GY23 seeded fixture transport distinction: original raw two-token VSA sum can exceed GOA cue bound [-1,1] and must refuse. Actual stock-produced canonical HarmonicCode 64D carrier, already used in stock acquisition and exact actual Page/Event fingerprint, can be passed unchanged into GOA instead; not a new normalization or externally invented geometry. Three genuine distinct actual initial physiological seeds separately verified on existing HMT14 fixture with fixed inputs, no statistical claims about production, no semantic readout efficacy. Raw ABI failure denominator unknown, no reconstruction.

### GY24: точная привязка запроса и controlled fixture law issuance

- `matches_direct_view_request` — дополнение к independent current-slot replay: точный caller scope/owner/generation/roles/depth/domain dispatch и ordered known seed prefix, все seeds при complete. Метаданные проверяются до восстановления геометрии; проверка тарифицируется. Foreign current view, в том числе closed-empty, не является результатом запроса.
- `u16_fixture_issuer` / `fixture_law_verify` — **fixture-only** внешнее предварительное выдание одноразового token и replay фактически обученных original U16 Laws/Selection при exact source/code pins. Отделить finite fit evidence, conditional proof, independent held observation; не создавать факт и не принимать его за эмпирическую авторитетность или production issuer.
- `canonical_stock_cue` — строгое преобразование фактического HarmonicCode в existing 64D interface, exact LE float32 bytes/fingerprint/signed-zero, no normalization, no identity/source/execution authority.
- Actual joint learned-law 3-source protocol: 6/6 первых двух acquisition и commits, 0/3 third guard, 6/6 unknown partial results; fresh-only guard 3/3. Exact typed missing mode/root:h questions, no fabricated endpoint. Отсутствие stock event не исправляется GOA и не доказывает конкретной химической причины. No GOA ticks; fixture source producer is not production.

### GY25: крупная локальная кардинальность и hard-cap resource contract

- `LargeCardinalityIntent`: explicit direct known subject typed request only, current issued HKBReadBinding/exact Map type, explicit scope pin, max_local_rows 1..4096, ≤8 seeds/≤16 roles, current exact view + independent sparse optimum audit. No arbitrary pair graph or full global HKB. Standard generic512 cap and native fingerprint allowlist unchanged. Logical work not byte/time/ATP bound. Large compatibility cardinality does not imply factual confidence or independent sources; no relaxed hypothesis promotion.
- Full/fast ResourceHint uses exact class, unbound canonical Q8 limit, exact owner/generation str and independently checks 0<=effective<=caller cap; same shadow pair gate. No resource hint overrides, malformed result refused before work.
- Experimental `repair_right_transitions`: bounded process-local transition shape reuse on actual current revised external Map; verify all demanded current slot endpoints, rebuild current witnesses and grounded root reachability, final complete independent verifier. V3 dense repeated prefix reduction not general; no default or persistent factual cache.

### GY26: общие префиксы в одном запросе, разреженная точная геометрия, общий ABI

- RecursiveIntent operator regular_right_shared_prefix (explicit): bounded same-current-call prefix frontier cache and separate independent set closure/proof/source witness validation; conservative shared prefix length≥2, independent current guards/catalog/fit, no unsupported-grammar fallback, no default change or cross-request factual cache.
- ScreenedNavigationIntent method exact_sparse: exact legacy producer and independent sparse replay (full finite/normalization; only exact zero cue coordinate skipped), current request binding and typed slots/rank/source/partial kept; dense costs more, no automatic activation.
- CompleteGeometryGateIntent separate geometry-only complete membership role menu: actual current scope, no source/object filters; independently replayed k+1 overflow witness lower bound, no rank/answer/source; complete gate only candidate/role applicability, no typed slot truth/identity or native authority. New intents excluded from stock fingerprint.
- Actual Orange pinned component role address prepare transport exact 15/15 synthetic Event fixture; current context reset can create fresh Orange lease on existing addresses but cannot requalify old GOA proof/source cut. Production native acquisition correlation and owner-issued actual 64D candidate geometry remain distinct absent seams.

### GY27: why-not и границы реальной стоимости/learnability

- RecursiveWhyNotIntent target known typed label or None current open unknown; actual current HKB binding/catalog, full current rooted proof/closure, exact slot census. Bare empty_census only default of this explicit mode; attributed/attributed_shared request exact current cause and source prefix, independent cause completeness. Unknown not negative, no invented object, empirical/fact/repair/identity or execution authority; cap/stale/clash no partial questions.
- Actual CPU calibration: equal-certified legacy graph-free vs large no clear general speed advantage despite logical savings; large support up to4096 valuable for shape. Long identifier bytes not bounded by same scalar units. Never present ledger as physical time/ATP.
- U16 actual author headroom and independent shifted prefix panels: exact finite oracle under equal caps leaves no quality gain and too little work headroom relative feature fee; no model trained under prereg admission. Experiment roadmap separate; no learned/native default.

### GY28: опциональный потоковый дайджест и обучение ценности наблюдения

- LargeCardinalityIntent digest_mode='legacy'|'streaming' exact enum, legacy default. Explicit streaming lazy imports view_digest_stream.py only after independent current view/optimum, exact canonical bytes/hash and same result/ledger; malformed serializer result/exception clears output, no aggregate fallback. No byte/time or ATP cap, no GraphView/HKB schema change/stock admission. Optional source profile must carry this module.
- Original author unchanged observation task has no multi-choice; separately preregistered multi-removal of original actual author rows offers genuine external observation action choices, no GOA HKB writer/hidden feature. Joint lookahead gains vs immediate greedy but strong static nearly ceiling; fresh one-step actual empirical grouped FIT gain table has genuine oracle headroom, CAL zero safe switches and overhead, no GATE/HELD activation. Strong visible sufficient static choice separate from learned. Keep exact independent current certification and source/hidden evaluation separation.

### GY29: ограниченное наблюдаемое соединение и почему вопрос исчез

- ObservedConjunctiveIntent exact PatternIntent/PatternBudget, explicit hash/hash_mrv only, current actual HKB and exact scope, finite caller named typed domains, source/role directed constraints, independent complete scoped slot/assignment/witness replay. Raw functional clashes before filters, nonfunctional multivalued branches nonunique (or strict singleton unresolved). No navigation/global completeness/deduction/truth/identity or stock fingerprint; cap/output incomplete no partial result. Separate optional bitset comparison qualified exact but negative work, not public.
- Detached followup_right_why_not: independently verify old on old actual Map, reject old receipt at new generation, recompute independently complete current goal/causes, classify independently observed-now versus still-empty/demanded/no-longer-demanded, newly exposed current slots and goal transitions. No claim historical parent authentication, no old evidence reuse/repair sufficiency; catalog drift, conflict, stale or incomplete refuse comparison. Cold current alone remains cheaper.

### GY30: learnable VOI shadow evidence, отдельный риск и versioned producer contract

- Frozen one-action actual external observation policy diagnostic only: tight gain≤complete actual prior demand reach under exact one-row insertion/acyclic contract; new same-design eligible observable switch cohort42 with20 verified gains0 losses conditional group CP upper.128328≤.20; broad separate192 worlds+6 but only12 switches upper.381646. No previous veto reset, no runtime/default/authority. Policy raw/source pinned; hidden/actual external evidence never training feature.
- Detached computation_risk_certificate grouped mean risk and group_event_risk_certificate exact ANY-event conditional group CP distinct estimands, predeclared multiplicity allocation, actual independent owner group eligibility, external exact replay/design, all-in cap/cost/coverage, no execution permission. Original U16 held effectively one author world, no pseudo-replicate confidence.
- GY28 exact source profiles including explicit optional stream only; regenerate for target merge. Versioned real HKB semantic issuer / actual Orange owner geometry / original native selected acquisition handshake identifies missing producer and independent conformance checklist. Current Wave42 requires independent sealed qualification of 262-file native tree (prior260 plus2 additions), no bypass.

### GY31: байтовый допуск, конечное гипотетическое дополнение и факторизованный count

- LargeCardinalityIntent max_serialized_view_bytes optional exact int0..64MiB only explicit streaming, byte count during bounded canonical UTF8, overcap suppresses digest/result/view/audit, same incurred scalar work. view_digest_byte_limit pure helper and view_digest_buffered lazy on certified cap path; fixed16KiB resource chunks do not qualify universal speed. Not whole query memory/time/ATP.
- RecursiveHypotheticalIntent explicit actual current HKB/caller law catalog/known typed target and finite typed proposal tuple<=64 plus acknowledged universe, exact chosen symbolic/exhaustive/branch; proposal IDs hypothetical only, direct root target tautology refusal, full independent minimal-plan family and literal overlay current witness, no partial cap proof. Actual reveal requires current pin and external fit requalification. No new fact/source, inference from unobserved, universal repair or native fingerprint.
- ObservedFactorizedIntent separate finite caller-known typed count/block/selected objective (optional all expansion), exact declared valid separator, current independent observed witness/slots, public exact method/qualification. Complete independent support keys optional vs full Cartesian default; verified count may survive output cap but no partial blocks/full assignments advertised complete. Not global domain/truth/identity or stock/native authority.

### GY32: независимый diagnostic gate, bounded advisory и актуальный цикл гипотез

- Frozen VOI broad768 actual authored fixture worlds learner558 vs guarantee520, switched loss upper.093141 but strict all-static guarded_shared subgroup veto202→201 from inherited abstention. New separate768 hard-zero current one-action declared contract plus unchanged table, filtered learner570 vs static541,60 switches29 gains0 losses, upper.091662 and no family loss vs all static. Prior veto history preserved; exact no-action and zero utility costs/feature ceiling, conservative signed mean lower negative. Narrow detached diagnostic, not general/native/production gate.
- Pure frozen advisory wrappers hash exact bounded policy/prior gzip buffers before parsing, no actual typed current/provider authority or HKB actions. Actual live integration requires independently issued provider availability and exact scoped demand/guard/features, cap precharge, current result receipt; aggregate feature input alone never authority.
- Detached hypothetical_lifecycle independently reverifies old and refuses stale current receipt, exact fresh actual proposed-slot observation vs absent/contradicted/ambiguous/stale; separate actual current proof, reissued exact caller finite universe and fresh remaining plans. Complete verified observation census can survive semantic goal refusal flagged explicitly no plan/proof; cap no partial. Old proposal identity is not source or observation.
- Detached structural count repair reuses only query-local structural counts, exact current rows and slot closure/witness full independent optimum audit; small stable-case savings, dirty negatives, no default/public or persistent store.
