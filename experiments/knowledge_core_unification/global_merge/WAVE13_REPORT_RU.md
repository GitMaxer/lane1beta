# Wave13 — выборочная интеграция Colors и ZANO после объединения main

Срез: 30.12.2026, 17:01 UTC; база строго **74630dcadee9e242da16f5aea97d72677e23757d** (Microfield01 CI 4/4). Проверены 113 refs, 32 открытых PR, 39 открытых issues. Сравнение всех refs выполнено по точным Git trees: путь считается совпавшим только при равных режиме и blob SHA. 11 refs уже предки main (включая main и две новые ветки), 22 refs имеют нулевой остаток по изменённым donor paths. Оставшийся путь не означает автоматически новый механизм: часть материалов ранее перенесена под другими именами или в проверенный архив. [Точный инвентарь веток](WAVE13_BRANCH_INVENTORY.tsv) и [карта выбранных донорских файлов](WAVE13_PATH_MAP.json).

С предыдущего среза Wave12 изменились пять цветовых/HMCE веток: Blue 50f7642b→be83a2f8, Orange d38ea2e7→5cd5d836, Purple 8e26ed72→687c7278, Yellow 6f44a5b5→55b83510, HMCE2 a6c9f47c→e63e84c5. Новая исследовательская ветка RFC32 8fb2a226. Другие отличия: объединённые main/multidimensional и две только что созданные независимые ветки, а также отдельная ops-публикация. Остальные исследовательские HEAD не изменились после предыдущего среза. 60 новых донорских путей отобраны; 8 из них локально исправлены и протестированы, 52 сохраняют exact donor blobs. Ни один файл ziwago/, training/, master, checkpoint или production default не меняется. Единственный workflow edit добавляет 37 detached проверок; исходные донорские workflow не переносятся.

## Что входит (только detached research/reference)

- **Blue V38**: ранний приобретённый адрес (owner epoch, row, точный FP32 cue) ограничивает scope корректировки read. 8/8 тестов, включая новое обнаруженное переполнение нормы (finite 1e308 -> zero direction), теперь отказ. V39/V39b — компактные исторические отчёты, seed4213 prior retention20/22 vs stock/sham2/22, A all22/24 vs4/24, B18/48 unchanged exact48/48. Это read-only correction на одном известном source registry, не обучение автономного роутера. Сырые V17f, V39, V39b остаются на точном donor ref и/или вне публичного архива; полная native повторная проверка не заявляется. V38 fit на нормальных входах сохраняет номинальную арифметику; дополнительный live contract не доказан.
- **Orange HDC236–239**: nested width basis, score-margin freshness certificate, сжатие deltas и mixed precision. 3+4/7 тестов; новые fail-closed проверки intermediate norm/gap/range/bound/stale+delta и decode overflow. В независимой проверке номинальные Blue/Orange результаты 500/500 совпали точно с оригиналом; не универсальная гарантия всех экстремальных операций. HDC240 исторический preflight: 48 настоящих score rows, точность0/48; nested binding median ~1.1e−7 vs stock .62–.79, согласованный победитель 6/6 vs0–3/6. Согласие не означает правильный ответ. База для fresh owners, не миграция learned weights.
- **Purple P92**: иерархическое направленное представление (world, context, trajectory, relation, ordered role pair), exact sparse/hash/bitmap hybrid candidate enumeration, 7/7 локальных тестов. Донорский отчёт 225/225 exact full path sets для всех arms, 1575 guarded native source queries; grouped hybrid index packet−9–14% vs grouped sparse, но только .07–.10% при учёте общей evidence/owner payload. HDC fingerprint filters медленнее; нет end-to-end speedup. Особенно полезно для Stream B. Нативный runner P92 (и его P58/исторические зависимости) не импортирован, отчёт ссылается на original donor.
- **Yellow Y220/Y221**: формальный detached механизм constrained opportunity, 3/3 tests; независимый exact ZIP SHA 31d4dd5fbc0465cbfc132a435672f48a0a9614b81c02497e998725e86cf69eb7, оба teacher modes по46 actual same-state W cloned updates. Повторно агрегировано: baseline deficit2.985745→2.648052 fixed-teacher; tradeoff2.985745→1.406355 (−52.9%) при teacher dot171.68955→164.49685 (−4.19%). Не новая native trajectory. Y222 & Y223 reports: 24 cloned ONSETs, tradeoff deficit−68.08% vs Y219 при teacher−2.83%; шесть affected STOP clones восстанавливают семь floor losses, teacher alignment−34.09%. Два source identities, не семь отдельных memories. Нужен prospective factorial ONSET×STOP на actual owners, native full-vocab+EOS и A retention. Y195 большие native archive parts, Y220 actual runner и Y222/223 active code не импортированы.
- **ZANO RFC32**: пять новых research paths. Reproduced defect: exported record aliased pair evidence; mutation accepted false pairs and nonzero correction0.00371896927 without new evidence. New detached implementation makes public pair rows immutable and export detached; array-backed evidence read-only, regression 12/12. Не security boundary against arbitrary private Python mutation. RFC32 prospective 1008 arms/6048 ticks remain unrun; no scientific/native permit. RFC22–31 source already present by exact blob, earlier research records preserved.

Root actual combined runner **37/37 PASS** (Blue8, Orange3+4, Purple7, Yellow3, ZANO12) and Yellow Y221 exact archived aggregation; verified against receiver's source dependencies and selected candidate contents. No new native training/GPU. Original donor reports and numeric evidence retained as historical, not rerun except Y221 component/archive checks. No blanket merges, no branch deletion, no new physiology. Updated smoke runs the exact same detached entry point on main CI.

## Что не входит, основные причины

- **HMCE2 Wave6** e63e84c5: prereg protocol and direct edits dendrite/Flat/phase_recovery. No native result yet; targets deferred Stage5 specialized reader. Keep Wave5 historical positive frame7/20 vs0/20, full no better than frame, held long responses0/6. HMCE branch 5f10a553 unchanged; group guard already admitted as research, remaining experimental reports not duplicate runtime.
- **Blue**: #112 targets historical multidimensional, is draft/conflict. V22 held literal novel source vectors mapped to trained physical keys, V20 adaptive matched no gain vs sham, V23 not byte parity, V33/34 calibration/held failed; no GPU or independent native memory read qualification. Remaining source maps and divergent legacy paths stay donor; do not overwrite existing receipts.
- **Purple P100**: 66 native calls/626 ticks exact restore; q distinction0/15→15/15, known exact6/30→3/30, half second-pair correct lost. P88 transport promising (60/60 lifecycle,720/720 exact tuples per arm; large reduction in detached frame packet) but missing P63/P73 dependencies, native deployment unverified; P93 migration owner authority gate, P94 old answer loss, P95 scope cleanup fails, P96/P99 lexical coverage without pole win, P97 0/20 selected events, P98 overlap below existing gate. Preserve held gate.
- **Orange**: HDC240 not native accuracy recovery, HDC223 authority/owner qualification unresolved. No production scorer/cache authority or width migration. **Yellow**: no new full-owner A→B→future native generation and retention from alternate ONSET/STOP trajectory; reports prove same-state feasibility only.
- **Frontier**: multidimensional 03.3.6 65/65 exact, 03.3.7 38/39, 03.3.8 43/44, 03.3.9 14/15; residuals only donor CI intentionally excluded. New independent actual defect reproductions #53 malformed roles and #54 zero/negative gain acceptance despite 29/29 existing tests. No active sign/duration policy; #101 fresh 4813 pass,4801 regressions, primary negatives fail. Keep actual source-phase evidence rather than import old duplicate stacks.
- **Other branches**: unchanged. #38/#39/#68 exact donor source Tests failure despite focused tests, source-specific G3/consumer qualification and mmap work remain. Deep/CAM owner archive, source revision/ABA, atomic lifecycle, current native admission not solved. CA3 pure branch artifacts already transferred; full native retention not proved. Additional old V614 FP64→FP32 fingerprint collision (5 donor tests passed yet distinct 1e100/1e200 become inf same hash); proposed strict FP32/model validation, held unknown native grammar still needed. This is Stream A candidate, not present wave. V616 distinct memory storage/readout promising for Stream B (A12/12 retained; B0 before consolidation, B10/18 after). No Stage5/6 changes. Older detached Web SLL interference ledger computes infinite margin for finite extreme values; held for finite export check.

## PR disposition (all 32 open at the audit cut)

- [#45](https://github.com/GitMaxer/lane1beta/pull/45): Whole owner restore lacks exclusivity/alias/ABA/atomic/resource proof. V586–588 still unsupported concurrent lifecycle; prior bool episode accepted with stale digest.
- [#46](https://github.com/GitMaxer/lane1beta/pull/46): Native TDR diagnostics already included; detached checkpoint transport only non-mmap, no owner/mmap/adopt/preloaded/ZIP expansion qualification.
- [#47](https://github.com/GitMaxer/lane1beta/pull/47): Hardened detached trust region integrated; eventless STOP, old drift already8.79× and unseen drift .97029.
- [#48](https://github.com/GitMaxer/lane1beta/pull/48): Same-snapshot train-only margin protection insufficient for held old/new; no native default change.
- [#50](https://github.com/GitMaxer/lane1beta/pull/50): Detached sleep stabilization: eventful held transfer/old retention не квалифицированы, нельзя заменить native policy.
- [#52](https://github.com/GitMaxer/lane1beta/pull/52): Causal stage gate already hardened main; register_before_reward 4.697×, A7/8 B0/8, STOP eventless.
- [#53](https://github.com/GitMaxer/lane1beta/pull/53): Quarantine cancels initial allocation drift, released B old ratio5.359×, B0/8; additional verified defect: release accepts malformed RolePanel boolean positions/negative or float target although _roles=False; fix shared validation and owner binding.
- [#54](https://github.com/GitMaxer/lane1beta/pull/54): Adaptive gains all fail (old ratio31–33×, A7/8 B0/8); additional verified defect: verify_gain_trace accepts zero/negative received and negative batch gain at tiny tolerance; fix strict >0.
- [#55](https://github.com/GitMaxer/lane1beta/pull/55): Diagnostic geometry vendored; post-A free7/16 unchanged,2/7 physical collisions, strict order0/5 vs1/5 stock.
- [#56](https://github.com/GitMaxer/lane1beta/pull/56): Early local9/16 vs7/16, validation A2/8, all5/12, collision margins unresolved.
- [#57](https://github.com/GitMaxer/lane1beta/pull/57): Qualified seed21/24 vs12 stock с 2 регрессиями, второй seed A2/8, property swaps96 ambiguous.
- [#58](https://github.com/GitMaxer/lane1beta/pull/58): Factor36/36 на двух qualified owners, unseen red0/24, swapped identity hidden/ambiguous; не устойчивое знание.
- [#59](https://github.com/GitMaxer/lane1beta/pull/59): Native SWR selective recovery0/8.
- [#60](https://github.com/GitMaxer/lane1beta/pull/60): Bounded dual17/64,0/32 reciprocal; strict43/64,16/32, premature EOS, answer-visible scaffold.
- [#61](https://github.com/GitMaxer/lane1beta/pull/61): Matched30° contrast ties84/112,0/24 premature EOS; aligned103/144 schema-assisted, no lexical qualification.
- [#62](https://github.com/GitMaxer/lane1beta/pull/62): Супервизорное multi-state восстановило8/8 replayed train old, но потеряло2/5 и6/7 прежних control.
- [#63](https://github.com/GitMaxer/lane1beta/pull/63): 659 report-only files, exact-head CI отсутствует; 47 vs24 writes/norm не matched, negative content/старое retention4/6.
- [#64](https://github.com/GitMaxer/lane1beta/pull/64): Guard10/12 vs4/12 преимущественно B→A; A→B не вырос, held pink lost.
- [#65](https://github.com/GitMaxer/lane1beta/pull/65): Отдельно сохранённая Stage133 evidence; native late pulse8/16 exact, held6/12, first content и role pair не улучшены.
- [#66](https://github.com/GitMaxer/lane1beta/pull/66): Fitted transport visible source/answers, contrast2 seeds вместо3, stock13→8/144, double0/54.
- [#67](https://github.com/GitMaxer/lane1beta/pull/67): ABC8/8→14/16→19/24→18/24, A4/8, ordinary B/C waves0/4; confound supervised correction.
- [#69](https://github.com/GitMaxer/lane1beta/pull/69): AMNL detached уже в main; native acquisition0/8, рост словаря/custom IDs/migration не квалифицирован.
- [#70](https://github.com/GitMaxer/lane1beta/pull/70): Assisted focus54/54 при 0 stock, второй термин в prompt и внешнее время STOP; unassisted doubles0. #86 detached уже в main.
- [#71](https://github.com/GitMaxer/lane1beta/pull/71): Detached recovery/drift/time coverage уже перенесены; реальная десятиночная политика не квалифицирована.
- [#83](https://github.com/GitMaxer/lane1beta/pull/83): Blue03M harness; независимый seed, assignment swap и held unknown physical states still required; не переносить исследовательскую политику.
- [#102](https://github.com/GitMaxer/lane1beta/pull/102): RFC28 уже research; same-probe selection не хуже ранжирования, у 60 выбранных точек геометрическая дырка, не переносить causal action.
- [#103](https://github.com/GitMaxer/lane1beta/pull/103): CI green, но waking_protection=True по умолчанию в training; нет полного terminal ten-night source proof.
- [#105](https://github.com/GitMaxer/lane1beta/pull/105): RFC29 уже research; gap −85.89%, forced error +9.83%, zero role/pair. Не включать policy.
- [#107](https://github.com/GitMaxer/lane1beta/pull/107): RFC30 уже research; coverage40.1→92.71%, но 0 permits/roles, все 12 held выбрали fixed-rank.
- [#109](https://github.com/GitMaxer/lane1beta/pull/109): RFC31 уже в main как research; same4 permits, only one new useful local correction, forced error .468→.590, gain .078%<5%, zero pair. Не активировать.
- [#111](https://github.com/GitMaxer/lane1beta/pull/111): RFC32 detached source переносится с исправлением alias: изменение экспортированной receipt больше не подменяет rejected pair. 12/12 чистых тестов; запланированные 1008 нативных arms ещё не квалифицированы, workflow донорский не переносится.
- [#112](https://github.com/GitMaxer/lane1beta/pull/112): Частичный перенос Blue V38 (исправлен overflow) и V39/V39b отчётов. PR направлен в историческую multidimensional, конфликтующий; фасад V22/V33–34 не доказал независимую новую физическую роль/адаптивный выигрыш, V23 owner parity не прошёл. В active runtime не входит.

## Open issue disposition (all 39 at the audit cut)

- [#17](https://github.com/GitMaxer/lane1beta/issues/17): ZANO Waves1–57 local systems, 17 exact changed paths of 187, earlier selected core; no current native whole-owner equivalence.
- [#18](https://github.com/GitMaxer/lane1beta/issues/18): Architecture audit stays open; new VSA/microzone/router and hypermemory streams replace older priorities, full stage5/6 deferred.
- [#22](https://github.com/GitMaxer/lane1beta/issues/22): Independent test desk stays open; next tests fresh source/phase and source-qualified memory.
- [#24](https://github.com/GitMaxer/lane1beta/issues/24): Master inventory retained; see 113 branch TSV and this report.
- [#25](https://github.com/GitMaxer/lane1beta/issues/25): Wave28b previously fixed foil crash; native diagnostic no broad acquisition/retention, checkpoint gate open.
- [#26](https://github.com/GitMaxer/lane1beta/issues/26): Delayed outcome and metabolic routing remain research without matched native role/retention.
- [#27](https://github.com/GitMaxer/lane1beta/issues/27): Flat precision policy vs CUDA load still needs paired owner/CPU GPU qualification.
- [#28](https://github.com/GitMaxer/lane1beta/issues/28): ZANO actual ATP settlement incompatible single-consume current receipt, held content0/18 EOS0/9; rebase required.
- [#29](https://github.com/GitMaxer/lane1beta/issues/29): CA3 loss-aware BPE cue, need held roles and genuine retention.
- [#31](https://github.com/GitMaxer/lane1beta/issues/31): CAM sphere-role detached infeasibility only, native role gate not passed.
- [#33](https://github.com/GitMaxer/lane1beta/issues/33): Leaf codec same-source callback/runtime qualification not completed.
- [#34](https://github.com/GitMaxer/lane1beta/issues/34): PR19 selected admission already main; residual physiology and perf unqualified.
- [#35](https://github.com/GitMaxer/lane1beta/issues/35): Swarm residual optimizations unchanged; don't impose unverified physiology.
- [#36](https://github.com/GitMaxer/lane1beta/issues/36): Night Lab detached prior diagnostic; same current-source requalification.
- [#37](https://github.com/GitMaxer/lane1beta/issues/37): NeuroTrust W77 preserves exact clock provenance, no positive replay benefit; native qualification open.
- [#38](https://github.com/GitMaxer/lane1beta/issues/38): 9ab170 trusted ordinary non-mmap correction, trainer uses mmap; resource/current-source qualification needed.
- [#39](https://github.com/GitMaxer/lane1beta/issues/39): SLL scalar fix candidate9ab170: 57 focused CPU + G3 preflight but historical source CI fails; no pin waiver.
- [#40](https://github.com/GitMaxer/lane1beta/issues/40): Native query aliases/retention open; V38/39 scoped reader only, no learned hidden generalization.
- [#42](https://github.com/GitMaxer/lane1beta/issues/42): Deep archive P1 V586–588 atomic owner, authority freshness/ABA, concurrency, resource proof incomplete.
- [#43](https://github.com/GitMaxer/lane1beta/issues/43): CAM CXLVIII deflation helps recurrence but locked gates abstain, ungated 1,404 novel→known, valid retention lost465/638; no runtime.
- [#44](https://github.com/GitMaxer/lane1beta/issues/44): CA3 source and old retention still open; six detached subbranches exact main, V38 scoped prelearned address and V39b read-only, not learned source induction.
- [#49](https://github.com/GitMaxer/lane1beta/issues/49): Native speech cycle V614 hardened detached reference useful Stream A; unsafe FP64→FP32 fingerprint collision found; V616 memory/read separation informs B, no native activation.
- [#51](https://github.com/GitMaxer/lane1beta/issues/51): Radical breakthrough successor trace/multiscale native admission still requires current owner controls.
- [#68](https://github.com/GitMaxer/lane1beta/issues/68): 8 invalid raw f_mod mutated actual owner; 47 tests focused but donor CI Tests red, new source-qualified G3 required.
- [#72](https://github.com/GitMaxer/lane1beta/issues/72): RFC19 research exact ancestor; held native routing and evidence gating unresolved.
- [#77](https://github.com/GitMaxer/lane1beta/issues/77): RFC20 source-qualified positions research exact ancestor, native observation gate open.
- [#79](https://github.com/GitMaxer/lane1beta/issues/79): RFC21 native trajectory research exact ancestor; raw archive not same as broad operator plasticity.
- [#80](https://github.com/GitMaxer/lane1beta/issues/80): A2960 native fact recall across contexts unresolved; detached ledger not sufficient.
- [#82](https://github.com/GitMaxer/lane1beta/issues/82): Blue03M independent context physical acquisition needs new held sources/seed, input specialisation Stream A.
- [#84](https://github.com/GitMaxer/lane1beta/issues/84): RFC22 research exact main, replay/control gate unresolved.
- [#87](https://github.com/GitMaxer/lane1beta/issues/87): Frontier0337 research exact main, workflow only excluded; actual free two-term retrieval gate pending.
- [#88](https://github.com/GitMaxer/lane1beta/issues/88): RFC23 research exact main, threshold atlas does not prove live useful action.
- [#93](https://github.com/GitMaxer/lane1beta/issues/93): Frontier0338 research exact main, phase release/termination gate still pending.
- [#94](https://github.com/GitMaxer/lane1beta/issues/94): RFC25 research exact main, native state-conditioned transfer not admitted.
- [#101](https://github.com/GitMaxer/lane1beta/issues/101): Frontier0339 exact research already main; 4813 pass,4801 fails and primary negatives fail.
- [#104](https://github.com/GitMaxer/lane1beta/issues/104): RFC29 research main, role/pair utility zero.
- [#106](https://github.com/GitMaxer/lane1beta/issues/106): RFC30 improved coverage, zero permits/roles.
- [#108](https://github.com/GitMaxer/lane1beta/issues/108): RFC31 no native promotion; conditional gain .078%, forced error increases.
- [#110](https://github.com/GitMaxer/lane1beta/issues/110): RFC32 исправлен export alias, но native gate unrun.

**Next:** two independent streams, no competing main: Stream A VSA/microzone/router gets V38 scope and V614 typed span candidate after fix, Stream B knowledge body gets P92 exact hierarchical lookup and typed paired/sequence features. RFC32/Yellow are optional detached mechanisms for later learning; Orange width is reference only while small organism is priority. Stage5 neural/dendritic readout and Stage6 Mesh/SDR deferred until the first four are validated together.
