# N63 — Independent cold source-owner process boundary and paid proof transport

Baseline N62 `7630ca0c` (structured code `a87a91ef`), exact dependency SHA-256 manifest `N63_SOURCE_PINS.json`. New detached research harness only; no changes to any producer/receiver default, HKB or native runtime, graph algorithms, decoder, ASAP, source or execution authority.

## Process and source contract

The harness uses actual separate OS subprocesses, not a second in-process view or shared Python cache. The coordinator builds a controlled actual HKB fixture and an explicit typed **raw request recipe** (raw packet hex, expected anchor/identity, chart scope/time/labels, support/fitting/select/residual inventories, mode, regularization, risk and held plan policy). It provisions separate on-disk source archive and recipe copies to each process. The initial local replica input costs are measured separately; no assumption that a producer's HKB proof is already trusted. There is no pickle or proof object, model coefficients, native C/ZAP, role lease, owner identity or live carrier transferred.

Producer restores its own cold HKB owner from the source archive, independently fits/calibrates its prior request proof from the explicit recipe using actual HKB reads, then issues the explicit full/N60/N62 wire. Actual file transfer to the receiver is exactly the paid advisory plus canonical request envelope (explicit kind/engine, byte SHA/length, recipe and baseline archive consistency fingerprints, and exact typed request commitment). The receiver route is explicitly selected by the harness, not automatically selected by caller wire or envelope. Header mismatch is refused before local source setup.

Receiver independently restores its own HKB archive and reconstructs the same prior request proof from its local recipe with actual HKB source acquisition, checks the explicit request commitment, then invokes the chosen current observer. Its actual current source reissue is a **separate physical HKB read pass**, not a trusted cached producer proof or local setup cache. All source reads and Frame serializers for setup and current issue/reissue are measured distinctly. Native metadata are only observed from the receiver's actual registered stock context after independent current proof validation. Fresh tiny Lane 1 source-only observation (actual local owner) and separate acquired-role component fixture (synthetic component Events, not learned physical responses) are each used once. Exact C64 fingerprints/role-field digests, stock ZAP/role records, page revision event labels and metadata match across routes and local stock observer. Deterministic metadata/lineage digest equality does not transfer a native issuer or lease across processes. Native source association, factual and old-skill proof, execution and scheduling remain false. No physical ticks, events, windows/deliveries or training, and ordinary observer calls leave HKB, native weights/clock/bank unchanged.

Negative controls use an **already changed separate on-disk local archive**, not an in-process mutation fallback in the final harness. The prior explicit request proof is independently rebuilt from the receiver's own baseline reference archive; the actual current changed HKB owner is then restored cold from a separately provisioned revised/revoked/foreign archive. This is a separate live owner and its exact archive bytes differ. Old wire cannot grant source authority from the prior reference. The extra archive bytes and source setup reads are explicitly separate; foreign actual current reissue is zero reads, not zero prior baseline setup reads.

## Validation

Four final strict focused tests passed (91.57s), including no missing-current-archive fallback (raw local recipe reconstruction with distinct owners and invalid expected identity, independent nine-process full/structured current and already-changed cold negative observation, recipe excludes any transported proof/native lease, malformed paid envelope refusal before local source setup). Fifteen normal valid producer+receiver pairs across full, N60 reissue/expand and N62 structured reissue/expand, with mathematically exact scientific receipt SHA and **identical actual local receiver C/ZAP/three-role metadata** across methods and process restarts. Two G132 shared-orientation/split-residual repetitions and one G134 three-distinct-orientation/split-residual panel per route. Each sender and receiver asserts correct local HKB snapshot and zero native mutation. Current benchmark normal receiver comprises two actual local stock contexts, each independently reissued.

Final separate cold archive stress: all 15 independent stale/revoked/foreign receiver processes across all five routes refused native metadata. Same-value residual revision / held relation revocation / foreign namespace actual current reads **154 / 154 / 0** respectively on every old wire; all five fresh current revoked diagnostics matched canonical current wire but still withheld native metadata. Extra local already-changed archive input sizes 131,324 / 131,491 / 130,915B. Current archive restore performs no HKB query calls itself; prior reference request proof reconstruction still has measured local reads. No source authorization inferred from identical archive bytes or a source label. Initial local mutation smoke is retained in a separate raw artifact but **not** counted as the final cold archived negative evidence.

## Source acquisition and paid transport

The explicit raw recipe is not a proof or a free cache. Each cold endpoint independently reconstructs model/calibration from its own source. G132 setup: **400 actual reads and serializers / 536,771 source bytes per endpoint**, G134 setup **544 / 729,512** per endpoint. On every route thereafter sender current issue 154 and receiver's two actual current observers 154+154. Total actual cold pair source reads including setup **1,262** G132 / **1,550** G134; source query+Frame bytes including setup 1,695,295 / 2,080,750. These are source-processing counts, not transported proof bytes. The 15 current benchmark pairs acquired 6,930 current issue/reissue calls plus 13,440 local cold proof-setup calls; no source acquisition skipped.

| scenario / path | paid wire+header bytes | local source archive + raw recipe bootstrap per endpoint | equal gzip6 wire + original header bytes (hypothetical) |
|---|---:|---:|---:|
| G132 full | 1,126,118 | 532,812 | 281,105 |
| G132 N60 compact reissue | 208,493 | 532,812 | 56,150 |
| G132 N60 compact expand | 208,492 | 532,812 | 56,149 |
| G132 N62 structured reissue | 208,496 | 532,812 | 56,153 |
| G132 N62 structured expand | 208,503 | 532,812 | 56,160 |
| G134 full | 1,125,744 | 532,815 | 280,702 |
| G134 N60 compact reissue | 209,200 | 532,815 | 57,155 |
| G134 N60 compact expand | 209,199 | 532,815 | 57,154 |
| G134 N62 structured reissue | 209,203 | 532,815 | 57,158 |
| G134 N62 structured expand | 209,210 | 532,815 | 57,165 |

One-off bootstrap G132 source archive 130,927B + raw packet recipe 401,885B, G134 130,909B +401,906B; both copied into each separate controlled endpoint, not hidden shared process state. Existing independently provisioned local HKB owner need not transfer this on every request. If one receiver has no prior source/recipe replica, include the full one-off input cost: full→structured paid total G132 1,658,930→741,308B (−55.31%) and G134 1,658,559→742,018B. If both endpoints need provisioning, count bootstrap twice. Compact wire itself + explicit paid commitment is −81.49% and −81.42%, respectively. All shared compact tables included. Gzip6 values from actual round-trip pure lossless compression of already-issued wire; compression is not an accepted observer format, hypothetical original envelope overhead charged.

Deterministic one-way transfer arithmetic only, **not an Internet test**. For G132 full→structured reissue (same source proof/metadata): at 1 Mbps +20ms, 9,028.94→1,687.97ms ongoing wire, or 13,291.44→5,950.46ms with receiver cold bootstrap. At 10 Mbps +5ms, 905.89→171.80ms ongoing, 1,332.14→598.05ms cold. At 100 Mbps +1ms, 91.09→17.68ms ongoing, 133.71→60.30ms cold. Equation is bytes×8/(Mbps×1000) + fixed one-way latency in ms, no handshake/RTT/network loss or bandwidth claim.

## Actual independent process CPU and Linux RSS

Current-only process measurements, two G132 repetitions (medians) and one G134 panel per path. Process CPU is whole independent child user+system, including imports, actual cold source restore/model calibration, current source operations and stock receiver fixture setup where applicable. Phase CPU isolates current sender issue and sum of two source-only/acquired-role receiver current reissues; setup proof reconstruction is separately measured in JSON. Peak RSS from Linux `ru_maxrss×1024` is whole process, not N62 Python allocation peak and not a native memory delta. Receiver includes local tiny Lane 1 initialization. Local subprocess elapsed wall also recorded in JSON. These are noisy independent cold process samples, not a network or universal speed claim.

| scenario / path | producer whole CPU ms | receiver whole CPU ms | current emit CPU ms | two current reissues CPU ms | producer peak RSS MB | receiver peak RSS MB |
|---|---:|---:|---:|---:|---:|---:|
| G132 full | 2,830.87 | 8,110.31 | 679.40 | 2,335.44 | 93.52 | 319.75 |
| G132 N60 compact reissue | 3,517.91 | 7,674.19 | 1,327.57 | 2,229.15 | 93.45 | 316.85 |
| G132 N60 compact expand | 4,814.37 | 8,255.39 | 1,794.43 | 2,205.22 | 93.16 | 316.07 |
| G132 N62 structured reissue | 5,092.99 | 7,092.16 | 1,482.54 | 1,853.45 | **89.98** | 314.11 |
| G132 N62 structured expand | 2,991.45 | 10,603.72 | 656.49 | 3,060.79 | **89.98** | **313.43** |
| G134 full | 4,124.85 | 7,074.55 | 879.41 | 2,337.20 | 93.66 | 320.16 |
| G134 N60 compact reissue | 4,005.95 | 8,505.18 | 1,109.27 | 2,556.98 | 93.78 | 316.75 |
| G134 N60 compact expand | 3,885.57 | 10,253.86 | 1,290.45 | 2,899.77 | 93.77 | 316.47 |
| G134 N62 structured reissue | 9,145.20 | 10,863.56 | 3,336.30 | 2,098.29 | **90.43** | 314.36 |
| G134 N62 structured expand | 4,694.89 | 12,653.92 | 1,451.09 | 4,459.66 | **90.43** | **313.73** |

MB decimal. Current process acquisition/serializer/digest outcomes are deterministic; cold startup and CPU sample timing differ substantially even for identical sender implementations (N60 reissue/expand share sender code; N62 two structured modes share sender code). In-process N62 paired CPU results remain the proper isolated optimization comparison; this test does not infer a process speedup from them.

N62 structured reissue current receiver phase CPU below old compact reissue on both measured scenarios (G132 2,229.15→1,853.45ms; G134 2,556.98→2,098.29ms), but sender/whole cold process CPU not consistently faster under contention and repeated proof/bootstrap startup. Structured receiver whole-process RSS improvements are modest versus N62's large isolated Python allocation reduction; native/import/setup memory dominates. No default switch or universal end-to-end cold speed claim. Compact still minimizes paid wire and the structured modes preserve source correctness across cold process boundaries.

## Artifacts and boundaries

`N63_RESULTS.json` contains only actual current-process records selected unchanged from original measured run `N63_INITIAL_MUTATION_RESULTS.json` (raw initial benchmark includes older local-mutation smoke rows; the current source path is unchanged). Final already-changed cold archive negative evidence is `N63_COLD_NEGATIVE_RESULTS.json` and is the authoritative negative experiment. Final harness has no local-mutation receiver fallback. New tests require actual changed archive for negative process cases.

Latest multidimensional `acb00ab9` AGN9B/I has unchanged runtime tree `9358e395`. Adds 11,112 actual CPU ticks, same two owners; active witnessed practice did not pass CAL or produce accepted writes. Actual CAL conductance changes open/shuffled107/192 vs109/192, open-cell sign0/192, spikes0/192, MESH0/96 both; no acquired or independently current old skill, language/EOS and raw traces local. Source gate remains CLOSED. N63 is external current-source observer and transport only, no active native experiment.

Reproduce current process measurement with `python -m experiments.knowledge_core_unification.goa_orange_observer_preflight.benchmark_process_contextual_cold_observer` (default current-only), cold negative archive stress with `--negative-only`. `--include-cold-negatives` runs both. Source pins documentary only; does not bypass current source qualification.
