# GOA-Orange · R01 — local harmonic reading and exact refinement

**Qualification:** detached component research on the current native `NativeKnowledgeCore` page model at base `d80d96b04a554cd5b6eb88cd7dcd6f97493de5e1`. No Flat runtime hook, replacement decoder, answer prediction, graph search, new HKB fact or native physical delivery is claimed. The bank used for these tests has public API-acquired pages, but `Event` inputs are synthetic component fixtures, not authenticated spikes. The HAPT data are real observations, with the same component-only restriction.

## Mechanism

- `code_from64` accepts the existing **strict typed 64D** canonical input (three unit subvectors); it does not normalize or replace source bytes. The current native `Layout` supports 256/512D pages with 64D canonical C and the pair-interaction blocks; raising page width does not silently increase FPE's canonical 64D.
- `LocalPhaseChart` applies continuous, independently typed FPE rotations. In a role plane, `z' = z exp(i Ω Δ)`. With Gaussian frequencies `Ω ~ N(0, σ⁻² I)`, the expected kernel is `exp(-||Δ||²/(2σ²))` for uniform unit plane amplitude. Fractional composition/inversion is tested at finite precision; it does not establish a globally injective metric or semantic causality. Finite-width periodic aliases remain possible. Chart and shift are query-local; unaffected typed roles keep their bytes. The chart doesn't alter or regenerate ZAP: `read` accepts only the caller's original source-current HKB activation and preserves its eligible zones/weights.
- The native score is an average of requested field cosines plus their active pair cosines (each clipped to `[-1,1]`). Knowing `m` remaining interactions, `U=(Σ known + m)/total` gives a safe upper bound. A small positive FP64 tolerance protects tie cases. A page is skipped only if the upper bound fails the threshold or `U*ZAP_weight` is **strictly** below the established kth rank. Equality is never pruned. Remaining candidates use the actual native CountSketch operator; final score and key tie order are bitwise-equivalent to `NativeKnowledgeCore.recall` at zero phase shift. Cached query norms and scalar saturation preserve the native FP32 expression. An optional adaptive computation order prioritizes likely low-value interactions per block byte; the certificate never relies on that prediction.
- `LocalReadingSession` makes one `bank.pages` call and creates a transient zone grouping of immutable page references. It does not duplicate persistent payloads or introduce a global search index. `read(..., zones=...)` selects only the original ZAP's authorized subset. `merge_zones` combines disjoint local top-k reads of identical geometry; it certifies global top-k only with full zone coverage or a strict score bound against every unseen zone. An incomplete read is never treated as proof of absence. `intersection` uses exact `(key, zone, revision, acquisition event, payload SHA)` identities and declares exhaustive threshold coverage only when both inputs are exhaustive; it is a geometric set operator over returned source records, not a logical truth or graph traversal.
- All sessions are revision-pinned; a stale/foreign activation or changed bank is rejected. Weak identity tracking rejects altered or foreign read receipts. Callers must serialize against bank writes because the current owner isn't thread-safe. `qualify_result` and `qualify_results(*results)` are public consumer-boundary checks: one additional authoritative page enumeration, immutable census identity and emitted page fingerprints are revalidated. Batch qualification deduplicates source fingerprinting and refuses the entire batch if any member is foreign, stale or altered. Read results are ephemeral and have **no** native physical-tick authority; do not promote them to RACR physical receipts. Role alignments, authoritative activation zone/weight, immutable source pages and acquisition event time remain separate. No runtime/native/HKB files are modified.

## Evidence

### Exact component synthetic panels

Run from the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_reading
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark --pages 512 --queries 18 --output experiments/knowledge_core_unification/goa_orange_reading/SYNTHETIC_RESULTS.json
```

- 10/10 tests, including 192 stock-native vs dense vs progressive panels across 256/512D and role masks; source-currentness, tie order, stale/malformed inputs, staged zones, FPE locality/composition and intersection completeness.
- Independent seeds 73101, 73107 and 73109; 512 pages each; 135 held queries, **135/135** exact dense/progressive/adaptively ordered results. 54/54 ordinary and 54/54 known-shift targets, 27/27 unknown synthetic query refusals. Known inverse phase shift yields 54/54 vs 40/54 without orientation. This is a deliberately constructed geometry stress, not evidence that the shift can be inferred from real context.
- The optimized dense reader uses precisely the same memory, scoring, activation, chart and output receipt; fixed progressive cuts payload bytes 32.5–41.0% on ordinary/phase cases, 65.1–77.9% on unknowns. Median latency 16.1–17.9 ms vs dense 17.7–20.1 ms ordinary/phase (about 9–12%); unknown 11.2–12.7 vs 17.6–21.0 ms (36–40%). Actual stock recall (where orientation is zero) is 64.4–74.8 ms in these measurements; this includes its different Python dispatch and page enumeration, and is not the primary speedup comparator. Optional adaptive interaction ordering saves slightly more payload but is generally slower on ordinary cases, so remains off by default.
- In the exhaustive control (`threshold=-1, limit=None`) every one of 512 pages qualifies; **all 1536 interactions** are read by both methods. No universal work reduction claim.
- Per-session persistent extra payload = zero. The chart, page/zone references, candidate tuples and receipt registry consume transient memory. Python peak allocations for one query (excluding session setup) were ~73–77 kB dense and ~87 kB progressive. Source payload digests are accounted separately from scoring slices. Bank/controller unchanged bitwise in every panel.

### Real HAPT participant-disjoint transfer, not language

Dataset: [UCI HAPT](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions), exact archive SHA-256 `4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09`. 358 labeled physical transition windows / 30 participants; actual labels are external scoring only. Three independent participant splits (12 FIT / 7 CAL / 11 HELD), one withheld activity per split, 120/117/118 FIT pages, 394 held queries total. Repeated participants across seed folds are not new independent witnesses. Initial/motion/terminal sensor descriptors use 8 standardized physical coordinates per role; FPE input and ZAP do not consume labels. ZAP is uniform to isolate C, with all eligible zones and exact source windows; CAL independently selects threshold for balanced correct known admission / excluded-activity refusal. No held calibration.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_hapt --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/HAPT_RESULTS.json
```

| Panel (held windows) | Exact dense/progressive | Payload cut | Dense/progressive median ms | Staged union |
|---|---:|---:|---:|---:|
| 73131 (129) | 129/129 | 71.9% | 3.84 / 2.24 | 32/32 |
| 73133 (132) | 132/132 | 81.2% | 4.00 / 2.25 | 32/32 |
| 73139 (133) | 133/133 | 72.1% | 3.07 / 1.78 | 32/32 |

**Negative control against strong Euclidean C:** use all 24 standardized raw physical features with exact distance, no projection loss; 192 bytes/page descriptors in FP64, within the same page-memory upper bound, not given extra dimension or observations. FPE known-class top1 **275/329** vs Euclidean **296/329**; independently calibrated FPE correct known admissions **137/329** vs **162/329**, unknown refusals **52/65** vs **56/65**. Euclidean median scoring ~0.06 ms, faster than the experimental HKB reader; this comparison does not imply the same relational payload or receipt contract. FPE geometry is **not** yet a superior default. The independently useful result is certified sparse refinement *of the chosen geometry*, with parity and lower HKB logical payload traffic. No claim that these real activities are newly acquired semantic laws.

### Metric and authority details

Every scorer uses the same source pages and activation; the exact reader reports both explicit page-authority enumerations (one per scoring session for both dense and progressive; a separately requested public `qualify_result` adds one more) and payload-block read counts. Dense and progressive do not differ in authority enumeration count; the savings are in payload slices and lazy query pair computations. Session metadata grouping visits each page once. Staging accesses only authorized zones, with overlapping reads explicitly rejected for merge. These are **in-process logical reads**, not remote network calls, CPU cache bytes, RSS, energy, or physical spikes. Latencies measured on one CPU/BLAS thread, and include scoring/receipt creation but exclude acquisition, FPE encoder training or data loading. Python peak allocation is sampled in synthetic benchmark only and is not process RSS. `SYNTHETIC_RESULTS.json` and `HAPT_RESULTS.json` contain all numerators and counts.

Primary research context: [Frady et al., Vector Function Architectures/FPE](https://arxiv.org/abs/2109.03429), random-feature kernel semantics; [Clarkson et al., Capacity Analysis of VSA](https://arxiv.org/abs/2301.10352), finite-width superposition/intersection capacity boundaries. Exact branch bounds and source currentness here are engineering additions, not claims from these papers.

## R01-b · batch qualification

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_qualification --output experiments/knowledge_core_unification/goa_orange_reading/QUALIFICATION_RESULTS.json
```

Three independently issued role-specific top1 receipts (16 triplets, half shared-source and half recombined, five repetitions) are qualified separately versus one batch. `CountingBank.pages` instruments actual accessor calls, not guessed I/O. For each of 512, 2048 and 4096 pages: 240 individual calls → 80 batch calls (66.7% fewer); 240/240 returned objects identical. Across all panels 720/720 exact receipt identities. Deduplicated fingerprint traffic falls by 33.3% on this paired workload; no digest shortcuts for distinct sources. Timing excludes scoring and is purely the live qualifier. Batch qualification still requires the live source to be current; no HKB/native authorization is bypassed. Stale revision, foreign session, altered result and out-of-band nonwinner-census changes are refused in tests.

## R02 · vectorized interval screen for repeated role reads (opt-in)

`PreparedRoleSession` extends the same live read authority and supports `prepare_role(role, code, activation, zones=None)` followed by `read_screened(prepared, code, activation, ...)`. Preparation may copy **only currently ZAP-authorized** zones. A later read must have a matching current activation and choose a subset covered by the prepared view. The whole live prepared array budget is explicit (`max_prepared_bytes`); preparing beyond it refuses, releasing a view releases its allocation. Prepared views are not durable HKB pages and do not manufacture a role address or a physical event. `result.receipt` qualifies through the same public `qualify_result(s)` consumer boundary. Old-source, forged-screen, insufficient-zone and invalid numerical cases refuse; the ordinary exact reader remains available. No default activation.

Each role holds an immutable temporary FP64 matrix of canonical source coordinates and original FP32 norms, not all HKB relations. The vectorized approximate cosine is used **only for bounds**. For canonical role width `d≤64` and checked norms `[0.999,1.001]`, use `γ_{2d+4}(u32)+γ_{2d+4}(u64)` times `1.001²` to bound the absolute dot discrepancy under CPU IEEE float32/64 arithmetic, plus a tiny/subnormal allowance. Use the same FP32 native norm product for the interval's denominator and a separate division-rounding allowance. Clip both interval endpoints to `[-1,1]`. Vectorized threshold/rank upper-bound screening excludes only impossible winners; all possible winners are rescored with the **actual original FP32** dot/norm/cosine and lexical tie order. No GPU TF32, lower precision or unrestricted overflow claim.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_role_screen
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_role_screen --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/ROLE_SCREEN_RESULTS.json
```

- 7/7 R02 tests: 270 exact comparisons spanning layouts/role masks/ZAP subsets/thresholds/FPE orientation, 9000 explicit randomized numerical intervals; 12 independent near-tie seeds, 144 exact threshold-boundary comparisons and 384 explicit intervals. An adversarial exact FP32 tie demonstrably produces the wrong lexical winner from raw FP64 ranking, but the screened method rescored both and chose the native winner. Subnormal, cancellation, malformed overflow input, stale authority, forged preparation, explicit budget and dormant-zone guards pass. Exact staged zone merging and batch qualification remain available on `result.receipt`.
- 144 held synthetic and 531 real HAPT actor-held role queries: **675/675** exact dense/screened source identities, all scores and evidence fields. HAPT used 181 FIT and 177 HELD raw windows on disjoint actors, external labels never consumed by this role-only transport benchmark. This is not a class prediction or new law claim. Raw unqualified BLAS top keys happen to match all 675 ordinary examples, but fail the near-tie controls and cannot authorize a native source.

| Pages / scope | Exact-role median dense → screened | Native source scoring bytes cut after setup | Setup all 3 roles | Break-even queries (mean-based) |
|---|---:|---:|---:|---:|
| 512 synthetic | 2.92 → 0.63 ms (4.62×) | 99.67% | 13.21 ms | 5.2 |
| 2048 synthetic | 21.52 → 1.28 ms (16.79×) | 99.90% | 54.64 ms | 2.4 |
| 8192 synthetic | 78.53 → 1.88 ms (41.78×) | 99.98% | 225.17 ms | 2.7 |
| 181 real HAPT | 1.87 → 0.99 ms (1.90×) | 98.90% | 11.71 ms | 9.2 |

Same native pages, ZAP activation, role dimension, threshold and exact result contract; `dense` is the stronger low-memory exact R01 reader. Both are within the same optional array budget ceiling; dense uses no prepared array. Raw unqualified vectorized BLAS uses the **same prepared matrices** and is faster (~0.15–0.50 ms here) but cannot guarantee a stable native winner. Three prepared roles retain `524 bytes/page` (268 kB / 1.07 MB / 4.29 MB / 94.8 kB); one role retains only `8*d+4 bytes/page`. This is a real memory trade-off, not equal actual memory usage. Build reads 256 canonical source bytes/page once for all roles. Per query the local FP64 matrix read traffic exceeds the original FP32 source block traffic (~2.05× here), although exact source slices touched after construction fall sharply. Thus this is a speed/read-side locality improvement, **not** an energy, total memory traffic, network HKB I/O or RSS reduction claim. Python query allocation sample decreases at larger banks; setup memory/scratch separate, 512-page prepared setup peak ~296 kB. In the exhaustive 8192-page return-all control, every role is rescored and screened time is worse (171.9 vs 150.5 ms). No default for one-shot or exhaustive requests; use only for repeated budgeted exact role top-k when measured setup cost is warranted. Entire bank unchanged after every experiment; no Flat modifications.

## R03 · carry-forward exact global incumbent, not a new ZAP policy

`read_staged(code, activation, stages=..., stop_early=True, max_stages=None, ...)` returns `StagedRead.receipt` and a trace of exact per-stage counts. The explicit disjoint zone plan is constrained to the original authoritative activation; rank/eligibility are unchanged. `continue_zones(previous, code, activation, zones=..., ...)` is the public live continuation; it first qualifies the supplied prior and inherits its role mask/threshold/k. A full activation pin (source, revision, zones, weights, energy, budget and feature bytes) now accompanies every issued receipt and can also be verified by `qualify_result(s)(..., activation=actual_activation)`. Even identical ranks with changed recurrent features cannot be carried across. The phase chart/shift, source cue, layout and exact score must remain the same. No stale, overlapping or fabricated receipt can supply an incumbent.

Each successive stage retains the exact previous top-k. Its kth `score*weight` is a valid lower bound on the final kth rank over the expanding zone union, so candidate upper bounds **strictly** below it cannot survive. Entire newly selected zones can be excluded before reading even one role if their authoritative weight is strictly below this kth rank (cosine score ≤1). Equal bounds cannot prune: an unseen page may own a lexically earlier tied key. Internal stages also reuse exact query-pair computations/norms and already issued incumbent source receipts. All counts are cumulative without rehashing retained incumbents; the final public consumer qualification still rechecks the full live census and emitted data. Internal continuation is same-session, revision-pinned and assumes serialized writers; external continuation incurs one additional authority enumeration. Full/partial threshold completeness is distinct from top-k certification; a budget-exhausted partial result is exact **only in visited zones** unless the strict existing unseen-zone certificate proves global rank. `stop_early=False` can force coverage, including safe zero-payload dominated zones; no native permission is derived from these detached results.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_carried_stages
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_carried_stages --output experiments/knowledge_core_unification/goa_orange_reading/CARRIED_STAGE_RESULTS.json
```

5/5 new tests, 22/22 combined R01–R03; 288 controlled comparisons of full/reset/carried/early/partial read, including unseen noisy combinations, FPE phase chart, different layouts and role masks, unlimited threshold sets, exact tied lexical winner in a later zone, full activation pin mismatch, stale/overlap/foreign guards and continuation from an R02 screened result. In a constructed dominant zone, forced coverage of all later zones reads zero payload; a strict tie at the maximum possible score still cannot stop early.

Paired **G06 reproduction**: identical 3 seeds, 4/8/16 zones, 512 pages, 24 held target IDs, 6 activation/k regimes, `.2` threshold, same nonadaptive stock ZAP. All **1296/1296** full, independently restarted staged, and carried staged top-k results match exactly. Every half-zone partial read matches full scoring restricted to its visited subset; every early global certificate also matches the full result. The early certificate frequency is unchanged from G06; this improves the work required for the same exact rank, not search recall.

| Activation / k | Early cert / half-budget cert (of 216) | Reset payload vs full | Carry payload vs full | Carry CPU speed vs reset | Carry CPU speed vs full |
|---|---:|---:|---:|---:|---:|
| uniform / 1 | 0 / 0 | 2.91× | 1.82× | 1.45× | 0.72× |
| uniform / 2 | 0 / 0 | 1.11× | 1.04× | 1.17× | 0.92× |
| independent energy / 1 | 181 / 103 | 1.51× | 1.39× | 1.15× | 1.05× |
| independent energy / 2 | 0 / 0 | 1.24× | 1.03× | 1.26× | 0.94× |
| constructed target-high / 1 | 216 / 216 | 0.13× | 0.13× | 0.99× | 5.70× |
| constructed target-high / 2 | 0 / 0 | 1.22× | 1.00× | 1.36× | 0.93× |

Median paired ratios; exact row records stored in checksum-pinned `CARRIED_STAGE_RESULTS.rows.json.gz` beside readable summary; one ephemeral session setup per arm; consumer qualification performed once after each timed score (one additional page enumeration per arm). The lazy query cache reduces query interaction calls to ~12.5% of reset in multi-stage full-zone regimes; no additional durable memory, only the current transient query pairs/incumbents. No local or physical HKB network I/O claim. **Still do not make serial zone refinement the default.** Carry cuts uniform top1 payload by ~38% relative to restarted stages, but full global progressive ordering is still substantially better there. Target-high early stopping remains favorable only in a deliberately constructed regime; the experiment does not learn ZAP alignment. The result is a safe stronger implementation of explicitly budgeted staged reading, not a general replacement for full progressive scoring.

## R04 · compact prepared screens with explicit quantization intervals

`prepare_role(..., storage='fp64'|'fp32'|'int16'|'int8')` keeps R02's default FP64 unchanged and adds optional compact **transient** array formats. Source pages, original activation and final exact FP32 score are identical. FP32 stores canonical source values exactly. INT16/INT8 use a fixed symmetric grid `scale=1.001/(2^(bits-1)-1)`; nearest grid rounding gives a coordinate error ≤`scale/2` plus conservative FP64 rounding allowance. Every prepared source row is checked against the resulting L2 bound `E=√d*(scale/2+margin)+margin`. The integer matrix is explicitly promoted to FP32 **before multiplication** (all its integer values are exactly representable, no integer-accumulator overflow). In the interval proof, `||p_hat||≤1.001+E`, the absolute quantization contribution is ≤`1.001E`, native and approximate accumulation-rounding bounds are separate, and the original FP32 denominator is unchanged. Only the upper bound can prune; exact native ties always rescore. No quantized score or source replacement can be admitted directly.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_compact_role_screen
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_compact_role_screen --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/COMPACT_ROLE_RESULTS.json
```

4/4 new tests: 432 exact randomized role comparisons/27,648 checked numerical intervals, 12 independent near-tie seeds/576 exact threshold-boundary comparisons/1,536 checked intervals, malformed overflow, integer endpoints, subnormal/cancellation, source-current/forged scope and explicit byte-cap guards. Raw approximate INT8/INT16 ranking fails near-tie controls; all certified exact results match. Four storage formats × 675 held synthetic/real HAPT queries = **2700/2700** exact native role receipts. All exhaustive controls rescore every row; no universal pruning claim.

| Storage | Retained arrays, 3 roles/page | vs FP64 | Max observed cosine interval error | Raw unqualified top-key agreement (675 ordinary/HAPT) | HAPT exact rows rescored (531 queries, k=2) |
|---|---:|---:|---:|---:|---:|
| FP64 | 524 bytes | baseline | 3.17e-6 | 675/675 | 1062 |
| FP32 | 268 bytes | −48.9% | 6.28e-6 | 675/675 | 1062 |
| INT16 | 140 bytes | −73.3% | 8.12e-5 | 675/675 | 1065 |
| INT8 | 76 bytes | −85.5% | 0.01934 | **582/675** | 2320 |

Same maximum live array budget ceiling; **one format resident at a time**. Actual retained memory differs as shown, no claim of equal actual use. Measured role score latencies, setup and paired direct exact controls (one CPU BLAS thread; shared host scheduling can vary):

| Panel (same source payload) | FP64 ms | FP32 ms | INT16 ms | INT8 ms | Independent direct exact ms |
|---|---:|---:|---:|---:|---:|
| 512 synthetic | 1.42 | 1.41 | 1.14 | 0.94 | 8.57 |
| 2048 synthetic | 1.50 | 1.19 | 2.30 | 2.33 | 18.45 |
| 8192 synthetic | 2.19 | 1.89 | 1.85 | 2.48 | 92.01 |
| 181 real HAPT | 0.81 | 0.92 | 0.98 | 1.08 | 1.59 |

The paired per-format direct exact latency and mean-based setup break-even are in `COMPACT_ROLE_RESULTS.json`; across these panels break-even ~1.5–7.1 role queries. Setup source payload is identical (256 bytes/page for all three roles), setup CPU costs differ. FP32 reduces retained arrays and local packed read bytes almost by half, with identical exact candidate counts in these panels and no promotion scratch. INT16 retains 26.7% of FP64 arrays; HAPT needs only 3 additional exact rescored rows. Integer formats pay explicit FP32 promotion scratch, so packed byte savings do **not** imply proportionate total memory traffic or query allocation reduction. Example HAPT local packed bytes FP64 16.79 MB, FP32 8.59 MB, INT16 4.49 MB, INT8 2.43 MB; either integer format also writes 8.20 MB of FP32 promotion buffers over the queries, with subsequent local read traffic. No physical I/O or energy claim. Setup Python peak (512 pages) ~305/173/120/87 kB respectively; query promotion increases temporary scratch at large banks. INT8 HAPT raw approximate misses 90/531 top-k keys and its larger interval deliberately rescans 2320 instead of 1062 exact rows; certified results remain 531/531. Real HAPT here tests exact source transport over 177 HELD/181 FIT physical windows and disjoint actors, not semantic classification or native organism spikes.

**Recommendation:** leave stock exact/full reading as default; for an already justified repeated prepared role reader, FP32 is the best straightforward memory/bandwidth variant. INT16 is a strong optional stricter retained-memory choice, at the explicit promotion/setup trade-off. INT8 is only an extreme memory-budget option with certified rechecks, not a standalone decoder or source ranker. All source payloads and HKB/runtime bytes remain unchanged.

## R05 · exact conjunctive/repeated geometric reading

`ConjunctiveSession` consumes two or more `ReadClause`s, each with its own immutable canonical query, source pin, phase orientation, typed role mask, threshold, original authoritative ZAP activation and optional explicit zone/k limit. Validate every clause before reading. The first exhaustive threshold result defines a source-exact candidate set; each later exhaustive threshold clause scores **only surviving current source pages** and uses the same native field/pair cosines with safe lazy threshold bounds. Every retained candidate carries separate exact evidence per clause and the same `(key, zone, revision, acquisition event, payload SHA)` source identity. The previous source digest is reused, not replaced. This is a geometric set intersection under the specified activations, not a proof of semantic truth or a graph search.

`ConjunctionResult` is deliberately not a standalone native-authorized `ReadResult`. A finite later clause must execute its **actual full scoped top-k**, because a local top-k among prior candidates could falsely retain a page outranked by a nonprior source. A source receipt from a partial/truncated prefix may contribute confirmed positives after all clauses resolve but cannot prove a complete intersection. Explicit zone subsets, truncated k, or a partial clause budget never produce a complete certificate. A validated exhaustive empty prefix needs no further payload scoring; even empty short-circuit cannot promote a skipped finite/partial clause to complete. `qualify_conjunction(result,clauses=...)` uses one additional live HKB census and checks every emitted source/evidence SHA plus all original per-clause pins. No external fact or native execution permission is asserted. An externally provided first receipt must first be live-qualified and match the first clause's exact source/geometry/activation/threshold/k and covered-zone subset.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_conjunction
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_conjunction --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/CONJUNCTION_RESULTS.json
```

6/6 new tests: separately pinned activations/roles, exact evidence on same source, global finite-k adversarial lexical tie, disjoint activation zones, empty first, truncated/partial prior, partial budget, FPE and pair-clause parity, foreign/stale/changed nonwinner census, return-all without false prune. In the finite-k adversary the first clause retains `z-target`, but the second global tied top1 is `a-other`; incorrectly taking local top1 would emit `z-target`. Exact conjunction instead returns empty and incomplete.

**554/554** independent full-clause intersection vs restricted conjunction comparisons, including same source IDs and every exact role/interaction score. Synthetic controlled 512-page combinations (3 seeds, 48 examples/regime) plus 133 real HAPT HELD windows each in two orders (not 266 independent actors). Both arms use the same source bank, activations, role geometry, thresholds and no persistent extra payload. Actual page-authority accessor instrumentation shows one session census and one final qualification census **in both**; reductions are in scoring blocks, retained evidence and source digest payloads, not an asserted remote HKB I/O count.

| Regime (exact comparisons) | Restricted payload vs full | Median score speed vs full | Full → restricted median ms |
|---|---:|---:|---:|
| selective role AND (48) | 42.6% | 2.53× | 15.39 → 6.05 |
| mixed pair/role AND (48) | 46.7% | 2.44× | 20.89 → 8.43 |
| broad threshold (48) | 60.9% | 1.86× | 19.54 → 10.31 |
| exhaustive return-all (48) | 100% | 1.20× | 26.83 → 21.73 |
| exhaustive empty first (48) | 37.5% | 4.04× | 21.84 → 5.35 |
| disjoint ZAP zones (48) | 13.6% | 6.95× | 10.84 → 1.53 |
| HAPT CAL order (133) | 60.1% | 1.74× | 4.52 → 2.79 |
| HAPT reverse order (133) | 51.9% | 1.70× | 4.52 → 2.77 |

HAPT 141 FIT pages from 12 actors; 84 CAL windows/7 actors; 133 HELD windows/11 actors, no participant overlap. Physical role descriptors and FPE remain the same; no labels consumed or discovered semantic truth asserted. CAL median per-role returned counts 61/67.5/72.5 choose natural 0→1→2. **Negative:** its deliberate reverse order cuts HELD payload further (51.9% vs 60.1% of full) at essentially the same latency, with exact identical source-set SHA on all 133 windows. Mere marginal CAL selectivity is not a robust ordering rule; role cost and conditional overlap matter. Do not claim learned ordering superiority. Independent full geometry remains the strong comparator.

In HAPT, restricted final qualification hashes 24.7% of the full-clause unique source payload, and score receipt hashing ~32–33%; 1.26–1.28× qualification speed. Retained exact evidence records ~62%. One sampled CAL-order HELD request's Python allocations peak ~89.6→50.4 kB; reverse ~88.7→58.4 kB, not process RSS. In selective synthetic AND, qualification hashes ~0.6% of baseline source payload; in return-all the same full hash set is necessary and qualification is slower (0.87×). No universal speed/memory claim. Checksummed raw rows are in `CONJUNCTION_RESULTS.rows.json.gz`; summary in `CONJUNCTION_RESULTS.json`. HKB bank bytes remained unchanged in every panel; all source records are component-only, no native activation or generation evidence.

## R06 · conditional cost-aware clause ordering, CAL-only

`OrderedConjunctiveSession.fit_order_policy(calibration_cases, groups, ...)` models a read-order problem over an already specified geometric AND; it cannot search HKB graphs, add facts, modify any C geometry, change thresholds or choose ZAP activation. The exact cost model currently **requires exhaustive, single-role, full-activation-scope clauses**. Mixed pair clauses have data-dependent interaction pruning, so are refused by this planner (ordinary R05 still accepts them). Clause structure, chart family, source owner and bank revision are pinned; `ordered_clauses` checks supplied held group is not one of CAL groups. `read_ordered` resolves exactly the same conjunction, never a native top-k or physical permission. Every held output still uses source-current qualification.

For each independent CAL query, read every clause fully once and retain only ephemeral exact source-identity masks `H_i` (hits) and `E_i` (eligible source pages). No repeated HKB reads for permutations. In a role-only clause `i`, block byte width is `b_i=4*d_i`. For order `(i₀,...,iₙ)`, the exact R05 scoring payload is

`first_payload[i₀] + Σ_j b_{iⱼ} |(H_i₀∩...∩H_iⱼ₋₁) ∩ E_iⱼ|`.

Receipt hash traffic is exactly the first clause's emitted-source hash bytes; final qualification hashes the final intersection (order-invariant). Metadata candidate counts follow the same prefix masks. Use **group-balanced** CAL means, not repeated windows as independent groups. Compare natural/reverse, group-weighted marginal hit count, independent expected cost/drop, conditional greedy expected cost per eliminated prefix page, and exhaustive optimal CAL permutation (2–4 clauses, at most 24 orders; 5–8 clauses greedy only). Optimize both scoring bytes alone and scoring+receipt+qualification logical source bytes. Profiles and their bounded packed bitset masks are discarded after fit; only aggregate order/cost estimates remain. No unrequested persistent index. Extra planner work is temporary, with explicit mask budget checked before any CAL reading.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_ordering
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_ordering --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/ORDERING_RESULTS.json
```

4/4 new tests. Every group-balanced predicted CAL permutation cost matches actual R05 scoring/digest/qualification/metadata counts in the controlled test. Conditional greedy defers a redundant clause in the constructed overlap control. Insufficient independent groups, exceeded mask budget, changed role/threshold/chart scope, unqualified/finite/mixed/partial clauses, overlapping HELD group, forged/stale owner and out-of-scope policy all refuse. Exhaustive search is capped; no graph traversal.

**4239/4239** exact HELD comparisons over 9 methods; 3 controlled synthetic four-clause panels (72 held queries) and 3 real HAPT 12 FIT / 7 CAL / 11 HELD actor splits (399 held windows across folds; not independent new actors when repeated). Every method has the same exact source intersection and evidence; source labels never enter cost fit. Greedy conditional matches exhaustive optimal order on both CAL objectives in all six measured panels, not a universal optimality proof.

| Panel | HELD score-byte optimized / natural | HELD score-only order total bytes / natural | HELD total-byte optimized / natural | Median total-runtime speed (greedy-total vs natural) |
|---|---:|---:|---:|---:|
| synthetic 77601 | 82.9% | 105.2% | 94.2% | 0.93× |
| synthetic 77603 | 85.6% | **129.8%** | 99.5% | 0.97× |
| synthetic 77607 | 76.0% | 91.4% | 91.4% | 1.08× |
| HAPT 76411 | 80.9% | 96.4% | 99.4% | 0.99× |
| HAPT 77611 | 84.6% | 100.4% | 76.4% | 1.09× |
| HAPT 77617 | 81.0% | 93.2% | 93.2% | 0.97× |

**Key negative:** optimizing score bytes only can increase total source traffic sharply because the chosen first clause may emit a much larger source-digest set. Include source qualification and receipt materialization, not just scoring slices. On HAPT, conditional score-greedy sometimes improves payload relative independent but only slightly (e.g. 76411 17,462 vs17,769 held mean scoring bytes); total-greedy vs marginal held total 104,297 vs105,493; 78,662 vs79,022; 113,611 vs114,423. No broad held advantage over already CAL-tuned simpler policies. Consumer syntax/order validation adds ~0.12–0.25 ms/query and most optimized orders do not beat natural latency in this implementation. CAL setup ~455–815 ms and 25–50 MB logical source traffic, 25/82–85 authority enumerations per source panel (one CAL qualification per case plus setup); exhaustive/greedy selection itself ~1.5–3.2 ms with no extra HKB reads. Total-byte savings imply **~1,087–44,486** held queries to amortize a new standalone CAL pass relative natural order (observed held sets much smaller); score-only ordering sometimes has no break-even at all. If exact CAL reads already exist for another purpose, conditional-cost analysis adds only small CPU work, but frequent changing HKB revisions invalidate the policy and require refit. Thus **do not default to new CAL ordering solely for speed**. Prefer fixed full/progressive or simple known-order reading unless enough stable repeated contexts exist.

Masks occupy ~10.6–13.8 kB logical ephemeral capacity across measured CAL panels (Python objects separately); retained order/cost aggregates ~1.7–5.3 kB JSON. No duplicate persistent HKB pages. All source payloads equal across methods, same activation and geometry, actual order-dependent read receipts differ only in sequence. Window-level latency medians, group-balanced HELD byte means, policy setup and order-overhead/amortization stored in `ORDERING_RESULTS.json`; checksum-pinned raw HELD rows in compressed archive. No native physical or semantic claim.

## R07 · receipt-only reuse of already available CAL observations

The dominant R06 overhead is new C scoring for CAL. If an ordinary operation **already produced complete exact role-threshold reads** in the same live `OrderedConjunctiveSession`, register them with `pin_CAL_receipts(clauses, receipts, group=..., observation_id=...)`. These are explicit external independent-group/observation IDs (HAPT participant/raw window ID in the test), not inferred from geometry or authenticated as external truth by HKB. The group/observation binding cannot be reassigned, the same receipt cannot stand for multiple observations, duplicate observations/tokens refuse, and the bounded observation registry holds no new source payloads. Registering a group does no C score or source-authority page read. The live token pins actual owner/revision, source geometry/phase, full activation pin, role mask, threshold, scope and exact issued receipt identities. Reject **all finite-k receipts even if untruncated**, partial scopes, altered/foreign groups, changed threshold/activation or stale source.

`fit_order_from_receipts(tokens)` validates these group pins, then performs **one batch live source census and deduplicated emitted SHA qualification**; no new canonical role/pair scoring or emitted source receipt materialization. It reconstructs the exact CAL source masks and R05 direct role-byte cost model (rather than blindly using a historical latency/score payload from another exact implementation). Existing historical read counters are included as historical observations, while `new_score_payload_bytes` and `new_source_digest_bytes` are exactly zero. The same group-balanced policy, greedy and exhaustive CAL permutations are produced as a fresh fit. Query order remains a cost heuristic, not native execution authority. No stale re-use across bank revision changes; out-of-band page census substitutions also refuse at current batch qualification. This is only applicable if the complete exhaustive receipts **already exist** for another justified task; never generate expensive reads merely to pretend calibration was free. A caller that only has top-k role routing results cannot use this shortcut.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_receipt_ordering
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_receipt_ordering --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/RECEIPT_ORDERING_RESULTS.json
```

5/5 new tests; 41/41 R01–R07 combined. Fit test traps any call to `read` during reuse, confirms zero new scoring and one real authority accessor call. Fresh and reused policies match every order and CAL cost. Strict group/observation/receipt pin, duplicate and foreign token refusal, top-k/partial/threshold/activation mismatch, nonwinner census mutation and stale-revision controls passed. Complete exhaustive carried receipts are also accepted, with the same direct role cost model.

Six paired synthetic/actor-held HAPT panels (same source payload, same CAL observations and group weighting): fresh fit vs reuse of independently issued complete receipts always has **exact identical policy estimates and selected orders**. 1413/1413 subsequent HELD method/source/evidence comparisons exact (natural, greedy-total, greedy-score; 471 held query windows/fixtures repeated by method). Real participant FIT/CAL/HELD disjoint within each split; repeated participants across folds are not new independent witnesses.

| Panel | Fresh incremental logical source bytes | Receipt-reuse incremental SHA bytes | Actual authority calls fresh→reuse | Fresh time → pin+reuse |
|---|---:|---:|---:|---:|
| synthetic 77601 | 30.70 MB | 0.524 MB | 25→1 | 648→25.9 ms |
| synthetic 77603 | 52.62 MB | 1.049 MB | 25→1 | 595→27.6 ms |
| synthetic 77607 | 25.57 MB | 0.524 MB | 25→1 | 759→27.8 ms |
| HAPT 76411 | 26.93 MB | 0.144 MB | 85→1 | 569→48.1 ms |
| HAPT 77611 | 26.37 MB | 0.143 MB | 85→1 | 475→54.8 ms |
| HAPT 77617 | 27.78 MB | 0.148 MB | 82→1 | 1051→77.0 ms |

**97.95–99.47%** less incremental logical CAL source traffic, **zero** new C scoring, ~8.7–27.3× less time than fresh CAL here. Historical ordinary full-read/receipt/qualification bytes, calls and time are retained separately in the result and are not represented as eliminated. Registration creates only tokens/identity maps referring to the existing receipts; no new persistent source pages, same ephemeral mask cap as R06. Fit still verifies live SHA across all distinct emitted pages once; no unverified persistent qualification reused.

Greedy-total HELD total logical byte break-even vs natural order changes from fresh → reuse: synthetic ~1448→24.7, 24303→484.3, 942→19.3 queries; HAPT ~44486→238.5, 1087→5.9, 3367→18.0. This can make a previously unjustified fresh CAL fit practical **only when exact historical observations already exist**, and benefits differ by source/context. End-to-end time is still not universally better: some panels have no positive mean time savings; HAPT favorable 77611 has ~170-query reuse time break-even vs134 observed HELD windows. Keep optional, not default, and invalidate on source revision. Receipt reuse cannot rescue a score-only objective whose total traffic rises. Raw HELD rows compressed/checksum-pinned beside `RECEIPT_ORDERING_RESULTS.json`. No network HKB I/O, native physical or semantic-generation claim.

## R08 · opt-in prepared interval screen over full/mixed C, including native CountSketch

`MultiScreenSession(bank,max_prepared_bytes=...)` / `prepare_C(code,activation,active=...,zones=...,storage=...)` / `read_screened_C(prepared,code,activation,...)` extends R02/R04 from singleton roles to the **original complete multi-role score**. Prepare only explicitly selected authoritative ZAP zones and requested source role/pair blocks; no global HKB index or durable duplicate. Current query geometry may orient C via FPE while preserving the original activation pin. Query interaction blocks are computed by the original native CountSketch operator; final page scores exactly re-use native FP32 dot/norm/cutoff and the stock role-then-pair accumulation order. The result is a regular issued read receipt for the same live `qualify_result(...,activation=...)` seam, not a physical Event. No prepared result bypasses current full census/source verification.

Unlike canonical roles, pair blocks can have different amplitudes and exactly zero/near-zero norm products. Cache native FP32 norm and upward FP64 norm bound per source block; use identical native FP32 norm product and `<=1e-12` zero-cosine cutoff. Integer storage uses **per-row** symmetric scale, nearest-grid absolute L2 certificate verified for each source row, explicit promotion to FP32 before dot, and separate original/approximate accumulation and division error bounds. If `p_hat` is dequantized row, the dot deviation's quantization term is `||q||*||p-p_hat||`; source/approximate norms bound the floating accumulation error. Compose conservative summed upper cosine bounds in original block order, then exact native re-score every candidate still able to pass threshold or beat the kth rank; ties are never pruned at equality. Malformed overflow/unsupported finite norm bounds refuse. CPU FP32/64 only, no GPU low-precision equivalence claim.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_multi_screen
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_multi_screen --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/MULTI_SCREEN_RESULTS.json
```

4/4 new tests, 45/45 R01–R08 combined. 768 exact comparisons/53,248 checked block intervals across layouts, multi/single/mixed mask order, all four packed formats, source rotations and ZAP subsets; 384 randomized full-score near-tie/threshold comparisons. Actual native CountSketch hash cancellation creates exact zero pair blocks, and near-zero products across native cutoff are tested. Explicit live byte budget, dormant scope, foreign/altered preparation, stale revision, out-of-band source census mutation and finite-FP32 overflow guard pass. No reconstructed interactions from a surrogate metric.

**996/996** exact native-component full/mixed score/top-k/source comparisons (4 formats ×249 queries: 72 synthetic, 177 actual HAPT actor-held windows). Same source pages, exact original geometry, threshold, role mask and activation. Synthetic cases include independent noise, unknown inputs and controlled inverse local phase shift. Paired strongest direct progressive R01 comparator; each prepared format separately resident under same maximum array cap, source scoring/receipt hashes/live qualification and setup measured separately. Real HAPT FIT181/HELD177 physical windows, disjoint participants, labels not used in read. This is transport parity, not semantic quality.

| Panel (source geometry) | FP32 direct → prepared median ms | FP32 source scoring bytes after setup vs direct | FP32 setup ms | FP32 retained array bytes | Mean setup break-even queries |
|---|---:|---:|---:|---:|---:|
| 512 / 256D full | 16.35 → 6.94 (2.36×) | 0.51% | 21.4 | 561,152 | 2.61 |
| 2048 / 512D full | 74.41 → 10.39 (7.16×) | 0.16% | 107.8 | 4,341,760 | 1.66 |
| 4096 / 256D full | 138.69 → 9.47 (14.64×) | 0.07% | 201.9 | 4,489,216 | 1.53 |
| 1024 / 512D mixed (1,0) | 18.13 → 4.28 (4.23×) | 0.31% | 23.7 | 757,760 | 1.73 |
| 181 / real HAPT full | 4.57 → 6.79 (**0.67×**) | 2.88% | 8.94 | 198,376 | **none** |

**Negative:** all four formats are slower than direct full C on HAPT (speed 0.53–0.67×). Prepared full geometry reads every selected block's local matrix for interval screening while the direct reader often only computes a subset of interactions. FP32 local matrix bytes are 1.78–2.17× direct source bytes synthetic and **3.02×** in HAPT, even though exact source-scoring slices shrink sharply after setup. Thus no universal traffic, energy or physical I/O reduction. All synthetic one-off queries including setup are slower than direct; repeated large source banks can amortize setup. Exhaustive return-all exact rescoring touches every page, and HAPT prepared exhaustive is slower (FP32 10.82 vs direct 6.23 ms). No default for small/one-shot/exhaustive workloads.

FP32 full 256D retains 1096 B/page, FP64 2120, INT16 680, INT8 424 (including per-block norm and integer interval metadata); full 512D 2120/4168/1192/680 B/page. Extra source copies are temporary but substantial; build reads original requested payload once (equal original page bytes for full mask). INT16/INT8 per-row packing costs explicit FP32 promotion scratch, not hidden; e.g. HAPT all-role run each integer variant +32.8 MB promotion writes, then local matrix compute. INT8 interval widths cause more exact rescoring (390 vs327 HAPT pages evaluated for FP32/64/INT16), but final receipts stay exact. All source-digest bytes identical to direct for each exact output, and a live consumer qualification is charged for all 996 prepared results. Actual scoring authority calls zero on both repeated session reads, one setup census plus one qualification per result; no hot-source qualification shortcut. Details/setup/peak allocations/zero cosine/stock operator counts in `MULTI_SCREEN_RESULTS.json`. **Retain R01 direct full/multi-role as default;** optional prepared FP32 for large repeated top-k under explicit memory cap. HKB and native runtime unchanged.

## R09 · one current 64D cue/ZAP plan, independent prepared role receipt batch

`PreparedRoleSession.read_screened_roles(screens, code, activation, thresholds=..., limits=..., chart=..., delta=..., zones=...)` returns `BatchRoleRead.results` and `.receipts` for up to three distinct already prepared singleton roles. This is intentionally **not** R08's combined multi-role score: each role keeps its exact native cosine, independent threshold/k, source key/tie order, evidence and certificate. Validate the original cue/activation and zone scope once, orient C once (if a chart is provided), reuse the activation/source pin, and memoize same-page winner SHA only within this single role batch. No query/orientation/hash data cached across calls, no ZAP modifications, no fabricated role lease. Any stale/foreign/duplicate/missing-zone prepared view or invalid role threshold/limit refuses before role scoring begins. Consumer must still perform `qualify_results(*batch.receipts,activation=activation)` with the live HKB census and current source hashes. Per-role `ReadCounts.source_fingerprint_bytes` accounts only new digest bytes actually hashed within the batch; the aggregate is the exact scoring-side SHA traffic. This is separate from the final mandatory qualification hashes.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_batch_roles
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_batch_roles --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/BATCH_ROLE_RESULTS.json
```

4/4 new tests, 49/49 combined R01–R09. 108 exact mixed-format, phase-chart, role-threshold/k and ZAP-subset receipts versus separate screen; instrumented one activation validation vs three. The same source top1 across all three roles hashes once rather than three times; three genuinely distinct recombinant role winners still hash three times. Independent lexical tie order and role-specific limits are exact. No hot repeated-call SHA shortcut: repeating a batch hashes its winners again. Stale/foreign/prepared-scope/empty activation and live source census mutation guards pass.

**1926/1926** exact singleton role receipts (642 batch comparisons ×3 roles), synthetic 512/2048/8192 pages plus 177 real HAPT held windows, FP32 and INT16 same prepared arrays/cap in both arms. Four synthetic regimes: shared target, recombined roles, known inverse phase chart, unknown. Scoring source slices, exact rescored row counts, local matrix traffic, promotions, final qualifier source hashes and all evidence scores are identical. Setup is the same. Actual activation validations fall **3→1** per cue; phase orientation (when requested) **3→1**. Both arms still incur one live batch qualification per cue, zero new page enumeration during repeated scoring, and one setup census. Synthetic shared or phase-shared top2 scoring-side digest bytes fall to **69.44%** of separate reads (−30.56%); recombined/unknown digest traffic unchanged. Real HAPT shared/different sources naturally mix, digest traffic falls to **95.76%** (−4.24%). No durable payload copies or score/rank amalgamation.

| HAPT prepared storage | Separate role scores median | Batched median | Median paired speed | Query allocation example separate→batch |
|---|---:|---:|---:|---:|
| FP32 | 2.56 ms | 2.42 ms | 1.05× | 23,259→22,960 B |
| INT16 | 2.35 ms | 2.26 ms | 1.04× | 23,331→23,032 B |

Synthetic paired speed varies from 0.89× to 1.36× across regimes/storage/size under shared host scheduling: phase-shared usually benefits (one orientation), INT16 shared-source cases can still be slower. This is an incremental convenience/receipt-traffic win for **already prepared, repeated exact role reads**, not a universal accelerator. No claim that final authority qualification is cheaper (same unique source set, measured separately); no physical/network/energy proof or new native decoder. Prepared array/setup cost remains exactly R04's trade-off. `BATCH_ROLE_RESULTS.json` plus checksum-pinned compressed raw rows document all comparisons. No default activation; native integration may explicitly opt for this equivalent batch shape where repeated role reads are warranted.

## R10 · hybrid canonical-only screen + lazy exact native pair refinement

`HybridScreenSession` directly reuses R04/R09 prepared singleton matrices; call `read_hybrid_C(screens,code,activation,...)` for a **combined full/mixed C score**, not independent role top-k. No pair block is ever prepared or approximated. Sum upward role intervals plus one per *missing* native interaction cosine, prune only impossible threshold/rank candidates, then re-score original exact FP32 roles and progressively refine lazy original CountSketch pair blocks with the tighter native upper bound. Final score uses original stock role/pair sum order and ties. Optional interaction-order heuristic is ordering only, never a proof. HKB/activation source identities, FPE chart, requested role order, prepared zone membership and final live qualification are unchanged. Existing role-only preparation can serve R09 or R10 within the same owner without another persistent C copy.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_hybrid_screen
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_hybrid_screen --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/HYBRID_SCREEN_RESULTS.json
```

4/4 new tests, 53/53 R01–R10 combined. 288 exact mixed-mask/phase/adaptive-order comparisons and 72 randomized near-tie full comparisons against both R01 direct and R08 full screen; actual native zero/near-zero pair, empty/dormant/foreign/stale and canonical-only budget guards. **996/996** exact held full/mixed results in the paired R10 benchmark, same R08 synthetic seeds/source pages and actual HAPT actor-held observations. FP32 and INT16 direct/full/hybrid paths all retain exact role/pair scores, thresholds, source keys and rank order. Actual same one setup census plus one live qualification census per result; no source shortcut. Each prepared mode separately resident under same maximum array cap; source build/score/receipt/hash and local matrix/promotion traffic counted separately.

| Panel (same native C) | FP32 direct → hybrid median ms | FP32 full R08 median ms | Hybrid source scoring bytes vs direct | Hybrid retained vs full |
|---|---:|---:|---:|---:|
| 512 / 256D full | 18.26 → 17.97 (1.02×) | 11.82 | 92.6% | 137,216 vs 561,152 B |
| 2048 / 512D full | 70.49 → 60.38 (1.17×) | 11.06 | 95.3% | 548,864 vs 4,341,760 B |
| 4096 / 256D full | 138.57 → 121.53 (1.14×) | 8.45 | 90.7% | 1,097,728 vs 4,489,216 B |
| 1024 / 512D mixed (1,0) | 32.69 → 9.17 (3.57×) | 3.69 | 59.9% | 204,800 vs 757,760 B |
| 181 / real HAPT full | 4.92 → 4.48 (1.10×) | 7.78 | 49.8% | 48,508 vs 198,376 B |

**Real HAPT improvement over full prepared:** hybrid INT16 direct4.55→3.94 ms (1.16×) while full INT16 is8.84 ms. FP32/INT16 hybrid setup2.96/7.32 ms, paired mean break-even ~4.1/13.7 queries; all one-shot costs still exceed direct. Hybrid halves exact source score bytes here and keeps lazy query interactions 525 (same direct, full eager531). No geometry quality improvement is claimed; only exact source transport under fixed C. Hybrid retained arrays 75.5% lower FP32 /79.4% lower INT16 than full on HAPT. **No total traffic reduction claim:** the explicit logical score-byte proxy `source-slice bytes + local prepared bytes + 2*integer promotion bytes` is1.236× direct FP32 and2.292× direct INT16 on HAPT, compared with full3.045× and7.537×. This proxy includes logical operations, not actual memory-bus/cache/RSS/energy. Synthetic full-mask hybrid often cannot reject near enough candidates from only role bounds; source reads remain ~91–95% direct and local arrays add traffic. Full R08 is much faster on large repeated synthetic banks when memory permits; direct remains the lower-memory strongest one-shot path. All qualification receipt/hash bytes match exact direct. Median times paired within mode on shared host; no universal speed guarantee, 4096 FP32 hybrid mean break-even absent despite better median. Keep all opt-in: **hybrid is the useful middle path for already prepared canonical roles and modest repeated real-context banks**, not a blanket default or replacement for full progressive. Detailed setup/per-source/local/promotion/authority hashes/return-all controls in `HYBRID_SCREEN_RESULTS.json`.

## R11 · contiguous authorized prepared slabs

Explicit `packing="slab"` on `prepare_role` or `prepare_C` reuses exactly the corresponding zone-packed source arrays but concatenates them once as immutable contiguous arrays. The per-zone blocks become read-only views (no additional retained matrix allocation), and contiguous *currently authorized* runs are exposed as views at read-time. Distinct ZAP weights remain per row. A dormant populated zone is a hard run boundary; no gather/padding or dormant matrix row is passed to the dot kernel. Empty zones have no source rows. Role batch, full prepared multi-role and canonical-only hybrid use the same interval mathematics and native exact rescoring; a mixed/nonmatching hybrid preparation falls back to original per-zone views. The default `packing="zones"` remains unchanged. The retained-byte cap counts the underlying numerical arrays once, not Python view/reference metadata; build concatenation needs temporary scratch beyond that retained budget, and actual setup peak is measured separately.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_slab
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_slab --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/SLAB_RESULTS.json
```

3/3 targeted tests including mixed integer/FP32, exact rows, empty and alternating ZAP scopes, native role/pair equality, unchanged qualification, actual observed matrix address ranges restricted to current selected zones, and stale invalidation. All 53 pre-existing reading tests pass. Same-source benchmark 512 and 4096 synthetic pages + HAPT actor-held 181 verified observations and 177 queries, FP32/INT16, 3 reader shapes, all/alternating/changing zone selections. **3,618/3,618 exact same-source query batches** (more individual role receipts), unchanged stock source/provenance, retained bytes, source build/score bytes, local matrix and promotion bytes across all panels. One limited caveat on arbitrary source distributions: full-screen all-zero interaction blocks can avoid loading the matrix in a standalone zero-only group; grouping that zone with a valid neighbor can read extra *authorized* rows. It is not a dormant source read and must be charged. This case is not present in the benchmark. One live authority setup census and one consumer qualification per batch, zero repeated score-authority accesses; no stale qualification bypass.

Structural result on 8 equal populated zones: all-zone matrix calls 8→1 per requested block; alternating isolated four zones 4→4; changing subsets benefit only from actually contiguous runs. For HAPT full scope, total role/hybrid calls 4,248→531, full C 8,496→1,062; changing half-zone subsets 2,124→1,311 role/hybrid and 4,248→2,622 full. Retained/setup-source bytes identical; concatenation transient peak can rise toward twice retained bytes. No physical memory-bus or energy reduction is inferred from logical slice bytes. Absolute wall timing is noisy on the concurrent research host; first/second run reported separately. Both layouts tested one at a time under same cap. Slab is useful for repeated broad overlapping scopes, not a default for sparse changing scopes or one-shot windows. No HKB write, geometry change, new physical decoder, or graph search.

Both runs passed 3,618/3,618 exact comparisons independently; current run also removes an initial benchmark-only page count accessor from the instrumentation (it was outside measured score/qualifier). HAPT all-zone observed median speed over zone packing spans FP32 role **2.30–6.13×**, full **2.02–4.81×**, hybrid **1.40–2.21×**; INT16 role 3.60–6.24×, full 5.05–5.73×, hybrid 1.73–2.02×. Full C 4096 synthetic repeated all-zone 2.79–3.28× FP32, 2.17–3.0× INT16. But alternating or changing scopes can slow considerably (as low as 0.22× noisy wall clock), and setup + one-off is inconsistent/slower on many panels. Query wall times are sequential per packing; reproducible operation-count result, not a paired latency guarantee. Setup traced allocation peak 1.06–1.99× zone packing. Both runs' raw aggregates (including retained/build/one-off/local/promotion/authority hashes) are preserved in `SLAB_RESULTS.json`; report exact structural savings over unstable timing.

## R12 · compact native interaction residual-norm upper bounds

`ResidualScreenSession.prepare_residual(...,active=...,coordinates=8|16|32|64,zones=...)` builds a bounded, temporary source-qualified pair view in addition to the R11 canonical slabs. For each native CountSketch source pair (p), retain an exact FP32 coordinate subset (S) of width at most (m), stock FP32 full norm, and upward FP64 full/residual norms. The fixed stride subset is deterministic and independent of held queries. Compute the stock query pair (q) once; a conservative upper dot bound is

```
native_dot(p,q) <= dot32(p[S],q[S])
                 + upper_norm(p[~S]) * upper_norm(q[~S])
                 + gamma_(2D+4) * upper_norm(p) * upper_norm(q)
                 + gamma_(2m+4) * upper_norm(p) * upper_norm(q)
                 + explicit roundoff/underflow allowance
```

Reproduce the native FP32 full norm product and zero cutoff; bound native division and clipping; reject unsupported nonfinite/overflow domains. Cauchy–Schwarz residual is an **upper bound**, never an approximate final score. The initial interval filter combines exact-source canonical role intervals and each compact interaction bound. For remaining possible candidates, exact original FP32 role scores replace their intervals, then each original exact pair score replaces its own residual upper bound. Only impossible threshold/rank candidates are pruned. Final source key, role/pair sum order, native scores and tie order are unchanged. Same live owner/current source/revision, exact role masks and matching canonical slab source order, no dormant row access, actual ZAP weights and final `qualify_result(...,activation=...)` remain mandatory. No HKB change or receiver activation. Requires at least two active roles; a singleton uses R02/R04 instead.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_residual_screen
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_residual_screen --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/RESIDUAL_SCREEN_RESULTS.json
```

4/4 targeted tests (60 reading tests including 56 pre-existing): 46,080 conservative intervals on native FP32-compatible random vectors including large/small magnitude, exact cancellation, aligned/opposite query, omitted-coordinate energy and zeros; unsupported overflow refuses. 384 exact mixed C256/C512 role masks/phase/ZAP-subsets comparisons, then 48 near-tie cases at thresholds adjacent to the actual exact median, zero/empty current/prepared activation, cap and stale owner refusal. No simulated encoder quality or native generation claim.

**2700/2700** exact component query results from 4 synthetic source banks and independently held HAPT actor windows (same exact source geometry as R10), two scopes/full and changing half, six prepared shapes. The R01 direct, R10 hybrid and R08 full controls are exact; all prepared models use R11 slab packing and FP32 canonical roles. Alternating paired direct/prepare timing, wall and process CPU measured, separately resident under same explicit array-budget ceiling. Every result incurs live authoritative hash/qualification, each session one source census; exact rescoring never substitutes a projected pair for original native source.

| Same native geometry | Compact selection | Retained vs full | Median CPU direct → compact | Hybrid / full CPU | Compact exact source slices vs direct (hybrid) |
|---|---:|---:|---:|---:|---:|
| 512 / C256 | 32 | 364,544 vs 561,152 B | 16.87→4.59 ms | 16.18 / 1.85 ms | 18.7% (91.5%) |
| 4096 / C256 | 32 | 2,916,352 vs 4,489,216 B | 136.93→12.06 ms | 121.08 / 2.99 ms | 8.9% (90.6%) |
| 2048 / C512 | 64 | 2,244,608 vs 4,341,760 B | 56.12→20.11 ms | 58.92 / 2.78 ms | 29.5% (94.8%) |
| 1024 / C512 mixed (1,0) | 32 | 356,352 vs 757,760 B | 17.58→2.74 ms | 7.40 / 1.23 ms | 13.7% (55.1%) |
| HAPT 181 / C256 | 32 | 128,872 vs 198,376 B | 4.66→1.83 ms | 1.99 / 1.28 ms | 9.7% (49.8%) |

Compact cuts retained array volume substantially between canonical-only hybrid and full R08 (e.g. C256 712 vs 1096 B/page, C512 residual64 1096 vs 2120 B/page). Fixed subset on C256 residual64 equals full pair retention and exact ranking, not compression. The side view must read the entire authorized original pair payload during setup to certify omitted energy; it does not save build source bandwidth. R12 32-coord C256 setup CPU ~22.8/181.5 ms synthetic512/4096, HAPT9.8 ms, paired CPU break-even ~2.1/1.6/3.7 queries. HAPT small/changing scope often favors cheaper canonical-only hybrid; residual32 changing CPU3.30 ms vs hybrid1.76. All one-shot setup remains substantial. Exact logical score-byte proxy including local matrix traffic is **not** a total traffic reduction: HAPT compact32 2.06× direct vs hybrid1.24× and full3.05×; 4096 compact32 1.37× direct vs hybrid1.39× and full1.98×. No memory-bus or energy inference. R11 full slab remains fastest where full memory is available; compact is an optional medium-cap repeated-ranking path. Neither fixed stride nor component route precision establishes semantic knowledge advantage. Details including source hashes, local/promotion bytes, CPU, setup and changing scope are preserved in `RESIDUAL_SCREEN_RESULTS.json`; no automatic/default selection.

## R13 · source-only top-energy residual coordinate selection

`prepare_residual(..., selection_policy="energy")` selects the top (m) coordinates by total squared native interaction energy across **only the currently authorized preparation source pages**, with stable coordinate-index tie order. No query or HELD data influences the selection. The original `"stride"` default is unchanged. Both policies now retain actual selected **and complementary** immutable uint16 index arrays, explicitly charged to the retained cap (2D bytes per pair, identical across widths/policies; previous R12 reported array-only matrix+norm volume before these index arrays were persisted). Query gather output and actual index bytes read per selected contiguous run are counted. The same residual Cauchy–Schwarz and FP32 interval proof holds for every coordinate subset; no approximate final rank. Source revision/scope/role/owner and live qualifier unchanged.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_energy_coordinates
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_energy_coordinates --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/ENERGY_COORDINATES_RESULTS.json
```

2/2 new tests (62 including prior 60), 24,576 additional arbitrary nonprefix interval comparisons including differing supported axes, source-only deterministic top energy, exact mixed authorization/threshold/tie/source receipt checks, identical retained/build bytes incl actual index storage, one-byte-short cap refusal and stale invalidation. **3664/3664 exact results** across fixed and energy policies, C256/C512 512/2048/4096 synthetic source banks, anisotropic zone support plus shifted queries, real HAPT 181 FIT and177 participant-disjoint HELD windows, full and changing half-ZAP selections. At same width/bytes both policies have identical local matrix/metadata/index, query gather, source build, receipt/qualifier hash bytes and stock query interaction counts. Different exact source rescoring traffic is the measured benefit.

| Panel, subset | Mean source pair energy captured stride → energy | Exact source scoring bytes, energy/stride all / changing | Median process CPU stride → energy all / changing |
|---|---:|---:|---:|
| 512 C256, 32 | 49.9→66.4% | 31.9% / 37.3% | 6.07→2.14 / 3.19→3.17 ms |
| 4096 C256, 32 | 50.3→67.0% | 17.0% / 24.7% | 11.88→4.18 / 14.43→5.24 ms |
| 2048 C512, 64 | 42.8→66.2% | 15.6% / 24.1% | 26.25→4.89 / 22.63→7.14 ms |
| Anisotropic zone shift, 32 | 45.4→99.0% | 26.4% / 11.6% | 1.56→1.28 / 2.51→2.00 ms |
| HAPT, 16 | 24.9→44.6% | 73.9% / 77.8% | 4.02→1.96 / 3.23→3.10 ms |
| HAPT, 32 | 53.0→71.2% | 70.8% / 74.7% | 1.63→1.58 / 2.68→2.55 ms |

Equal byte budget at 4096 C256/32 = 2,916,736 B incl384 B indices; HAPT/16 =94,504 B and HAPT/32 =129,256 B incl384 B indices; C512/2048/64 =2,245,504 B incl896 B indices. Energy source setup requires extra float64 source projection-energy scratch (traced peak ~1.23–1.33× fixed stride; both already read same source payload). Width64 C256 is the entire pair, policies exact identical energy/source reads: no benefit. **Adverse timing:** anisotropic8/16 and some smaller changing scopes can be slower despite lower exact payload; e.g. anisotropic16 all CPU2.11→4.60ms, 8 changing4.88→6.86ms. Times sequential separately resident under same cap, process CPU reduces scheduler idle noise but no universal latency claim. One-off may be worse including setup, and local/query index/gather bytes remain, no physical bus/energy reduction inferred. Source energy is a numerical routing property only, not adaptive semantic interpretation. Keep energy as explicit useful option for repeated medium-cap interaction ranks; do not activate a broad default.

## R14 · call-local query residual context across selected fragments

Explicit `read_residual_C(..., reuse_query_context=True)` reuses only query-side pair norms, selected coordinate vector, and omitted-coordinate residual norm within this single actual cue/ZAP/phase call. Context is private, associated with the identical actual query array and identical immutable selected/complement coordinate arrays of one native pair; a different query, pair or coordinate identity refuses. Query full norms build lazily at the first selected run, coordinate gather only at first **nonzero native denominator** run. A zero-only first run does not gather; subsequent valid runs can safely complete the same private context. Every selected source matrix run still executes its own FP32 dot and same certified bound; no dormant matrix row, altered source state, approximate final score, or cache across calls. Native exact scores and live source hashes remain authoritative. Default false until caller explicitly opts in.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_query_residual_context
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_query_residual_context --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/QUERY_RESIDUAL_CONTEXT_RESULTS.json
```

2/2 new tests (64 including prior 62), zero-only/lazy valid following run, disallowed distinct query/index identity, exact role/pair masks/phase/empty/alternating/subscope and stale source. 1446/1446 exact same-source batches, 4 synthetic panels plus HAPT181 FIT/177 actor-held, stride16 and energy32, full/alternating/changing ZAP. Paired alternating arm order on the same live prepared session. All retained/setup/source exact slices, candidate bound arrays, matrix calls, numeric matrix/metadata bytes, native operator counts, receipt/qualifier hash bytes identical. Only index and query gather work is removed; both arms still qualify independently. One setup census and one consumer qualification per result, repeated score authority calls zero.

| HAPT same prepared view | Full-zone paired CPU speed | Alternating 4 isolated zones CPU | Changing half-zone CPU |
|---|---:|---:|---:|
| Stride16 | 1.01× | 3.58→3.04 ms (paired1.17×) | 2.94→2.69 ms (paired1.11×) |
| Energy32 | 1.03× | 3.77→3.17 ms (paired1.17×) | 3.11→2.74 ms (paired1.11×) |

HAPT total query-side contexts and projections alternating **2,124→531** (−75%), changing **1,311→531** (−59.5%); index/gather bytes cut in same ratio. Logical score-byte proxy including query gather reduces 4.7–5.6% for alternating and2.4–2.8% changing HAPT. On a single contiguous all-zone run there is no query reuse opportunity; same bytes, context overhead may harm latency. Synthetic paired CPU speed alternating1.02–1.15× and changing0.85–1.28× (not universal), small allocation peak change (HAPT alternating +~0.9KB). Reuse changes neither setup nor retained view. It is an optional low-risk within-call acceleration mainly for fragmented authorized selections, not broad default or physical memory-bus/energy claim. Detailed paired CPU/wall/gather/index/authority/peak/one-off results in `QUERY_RESIDUAL_CONTEXT_RESULTS.json`.

## R15 · certified canonical threshold before compact interaction screen

`read_residual_C(..., lazy_pair_threshold=True)` is an explicit opt-in. Before any pair query operator or pair matrix run, reject only rows satisfying

```
min(1, (sum(canonical role cosine upper bounds) + number_of_native_pairs)
       / number_of_total_blocks + outward_roundoff_margin) < actual_threshold
```

This is the actual user threshold, **never** a guessed top-k incumbent. Every not-yet-read native pair cosine contributes at most one. Remaining eligible rows retain original source addresses, order, ZAP weights and interval math. Contiguous eligible rows use views; noncontiguous eligible rows are copied exactly to private scratch, only from already-authorized source matrix rows (no dormant rows, no source changes). Count copied prepared numerical bytes separately and also charge subsequent kernel read and scratch write in logical proxy. If no eligible rows in any selected run, stock query CountSketch pair operations never run. R14 call-local query norm/gather reuse remains compatible. Native exact scorer, conservative query bounds, threshold/tie/rank, source-current owner and qualification unchanged. Default false.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_lazy_residual_threshold
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_lazy_residual_threshold --hapt /path/to/HAPT.zip --output experiments/knowledge_core_unification/goa_orange_reading/LAZY_RESIDUAL_THRESHOLD_RESULTS.json
```

2/2 new tests (66 including prior64): actual contiguous/gathered source row arrays, 360 exact masks/phase/threshold/top-k/all/changing/empty scopes against direct and R14, threshold−1 exhaustive rejects no rows, threshold1 random unknown rejects all canonical and runs no pair operators, stale source guard. **3408/3408 exact** component results against current direct oracle: three synthetic source banks and HAPT181 FIT/177 actor-held, broad0.2/high0.85/very-high0.96, changing half zones. Same session/source/cap, FP32 canonical slabs and energy residual32 C256 or64 C512; R10 uses only canonical arrays (residual resident for all arms, untouched by R10), R12 eager, R14 eager call reuse, R15 lazy+reuse. Rotating arm order, actual stock pair operator, local/copy/receipt/qualification bytes tracked; no stale source shortcut.

| HAPT threshold/scope | R14 → R15 pair rows screened | Pair query operations | R15 logical byte proxy / R14 | Median CPU R10 / R14 / R15 |
|---|---:|---:|---:|---:|
| Broad .2 all | 96,111→96,111 | 531→531 | 100% | 1.77 /1.45 /1.52ms |
| High .85 all | 96,111→14,910 | 531→501 | 67.4% | 1.42 /1.50 /1.58ms |
| High .85 changing | 48,042→7,482 | 531→495 | 67.4% | 1.57 /2.23 /2.29ms |
| Very-high .96 all | 96,111→792 | 531→192 | 39.1% | .78 /1.53 /.76ms |

HAPT .85 all 88/177 queries still have hits (89 empty); .96 only6/177 have hits, 113/177 avoid all stock query pair ops, 171 empty. Exact source rescoring payload identical to R14 in these panels. Noncontiguous scratch copies2.21MB for HAPT .85 all are charged; despite reducing pair rows, this makes .85 slower than canonical hybrid and slightly slower than eager residual. **R15 is not a broad accelerator.** High synthetic .85 arms returned no hits, so negative exact rejections only; very-high .96 synthetic all rows canonical-rejected and all pair query ops skipped, local proxy24.4–37.6% eager. Broad .2 rejects no canonical rows and adds filter overhead. Thus keep R12/R13 for ordinary prepared rank, R14 only fragmented runs, R15 only an explicit very-selective threshold path if a residual view already exists; R10 canonical-only remains a strong lower-memory alternative for many high/refusal queries. No automatic/default policy, physical memory-bus or novelty/semantic improvement claim. Detailed exact source, scratch, operator and timing controls in `LAZY_RESIDUAL_THRESHOLD_RESULTS.json`.

## R16 · locked independent held qualification and integration consolidation (no new mechanism)

Before reading raw MHEALTH descriptors, committed `CONSOLIDATION_POLICY.json`
(local lock 70a5edf, file SHA256
0982e99efd00a7603cc215184320a99a05281515d02884a49b416fd046cbcdbb).
The benchmark verifies this hash and the official
[MHEALTH archive DOI](https://doi.org/10.24432/C5TW22), archive SHA256
16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0.
Only acceleration columns (ankle 5–7, arm14–16, chest0–2) and activity label23
are loaded, **no ECG, vital, gyroscope or magnetometer measurements**. Source
windows are 100 samples (2s), non-overlapping uniform nonzero activity; label
used only for stratification and detached correspondence reporting, never
query ZAP or feature fit. FIT-only feature normalization; three sensor
descriptors expressed through native C64 FPE chart plus stock C256 pair
operator. This is actual observation geometry in a detached source fixture,
not real Flat spikes or language/semantic learning.

Two predeclared splits each 6 FIT /2 CAL /2 HELD actors; held actor sets
[6,4] and [8,3] disjoint, FIT actors overlap between splits. Only ten actors
total, CAL only two per split: limited generalization. Activity12 excluded
from all FIT pages as an out-of-support control. Neither CAL nor HELD is used
to tune the locked HAPT-derived policy. Each split 1056 observed FIT source
windows /144 CAL /144 HELD, from 3313 uniform windows in verified archive.
Thresholds .2/.6/.85/.96, all/alternating actual ZAP scopes, top2. Locked
consensus: direct R01, canonical R10, full slab R11, medium-cap energy32 R13,
same residual with R14 reuse only fragmented and R15 lazy only explicit
threshold >=.96. No runtime default selection.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_mhealth_consolidation
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_mhealth_consolidation --mhealth /path/to/mhealth.zip --output experiments/knowledge_core_unification/goa_orange_reading/MHEALTH_CONSOLIDATION_RESULTS.json
```

**23,040 exact source-current reads**, consisting of 4,608 direct oracles
plus **18,432/18,432** exact prepared comparisons, independently split CAL and
HELD (9,216 prepared HELD comparisons). All exact source keys/revisions/event
fingerprints, native per-role/pair scores, weighted ranks and threshold results
agree with direct. 48 additional actual stock `bank.recall` top2 checks
match exactly, with exhaustive threshold oracle for sampled completeness
claims. Each result gets live qualification, 23,040 query qualification
censuses and zero repeated score-authority accesses; each setup one source
census, no hot-cache qualification bypass. The bank fingerprint is unchanged
through benchmark reads.

| Locked HELD all-zone threshold .2 | Split1 median CPU | Split2 median CPU | Retained array cap / actual used | Exact source score slice bytes vs direct |
|---|---:|---:|---:|---:|
| Direct R01 | 23.50ms | 27.36ms | 0 prepared | 100% |
| Canonical R10 | 4.19ms | 3.84ms | 283,008 B | 20.2–21.3% |
| Full FP32 slab R11 | 1.81ms | 2.01ms | 1,157,376 B | ~0.7% |
| Medium residual energy32 R13 | 2.83ms | 2.58ms | 752,256 B | 3.8–4.0% |
| Locked consolidated R13/R14/R15 | 2.66ms | 2.60ms | same 752,256 B | 3.8–4.0% |

Medium residual uses ~35.0% less retained numeric memory than full, at
8.8–10.5× ordinary all-zone direct CPU in these two held splits (full still
faster at its higher cap). Setup CPU hybrid24.1–35.6ms, full53.9–55.5ms,
residual47.4–97.2ms; one-off preparation can lose. Logical score-byte proxy
at .2 all still medium2.47–2.49× direct, full3.74–3.77×, hybrid1.12–1.13×;
these are distinct from source slice savings, no physical bus/energy gain.

Fragmented alternating .2 held: residual4.17→3.50ms and4.16→3.67ms with
R14 reuse, same exact source slices, query gather442,368→110,592 B per
split (−75%); canonical hybrid4.44/3.30ms can win. For .96 all, locked
R15 reduces logical proxy residual2.70→1.20× and2.66→1.26× direct,
stock query pair ops432→315/336, same exact source rescoring. CPU modest
1.51→1.44ms and1.87→1.82ms; canonical hybrid/full remain competitive.
Alternating .96 combined R14+R15 4.33→3.51 and4.17→3.19ms; hybrid
1.79/2.61ms better. No universal accelerator or automatic default.

Incidental known-activity correspondence under ordinary .2 all retrieval:
245/264 HELD top1 shares the recorded activity (physical descriptor
similarity only); all24 withheld activity12 windows still return a nearest
known-source hit, so **novel semantic recognition is not solved**. Threshold
.85 refuses23/24 withheld, but .96 refuses24/24 at only124/264 known windows
admitted (122/124 same-activity). This is an exact threshold/coverage tradeoff,
not proof of learned unknown semantics or a recommended default threshold.
No source page/activity labels influence the scoring operators themselves.

After both read benchmarks, independently revised one detached source slot's
ankle role using a later genuinely observed window of the same subject/
activity (both original/donor raw hashes recorded), exact CAS revision0→1,
other two role fields unchanged. All **2110/2110 unrelated native page objects
and hashes preserved**, **6/6 old/foreign receipt/prepared-view refusals**,
**16/16 fresh exact reads** from newly prepared current owner. This is a
verified source-side change in detached test HKB, not organism live learning
or automatic fact correction.

Final integration guidance in `READING_SELECTION.md`; combined rank is not
a role-specific RACR address, use independent R09 receipts for that native
boundary. No automatic dispatch, no physical native activation and no
semantic-learning claim. 68 targeted reading tests including 2 new locked
policy/budget/revision fixture checks; all outputs and per-CAL/HELD/per-scope
metrics in `MHEALTH_CONSOLIDATION_RESULTS.json`.

## R17 · observed typed GTDB C64 navigation: hierarchical phase binding versus strong source-prefix controls

This is separate from R01–R16 source score transport and GEO11 rank-distance
geometry. It encodes only *directly supplied* GTDB R220 typed lineage prefixes
into actual canonical `HarmonicCode` FP32 64D (24/24/16), preserving C/ZAP
separation: the requested rank/role read scope is an explicit task parameter,
not an activation plan minted by geometry. There is no graph traversal,
taxonomy inference, sequence/phylogenetic evidence, live HKB write, native
carrier authority or semantic/language claim. Source truth remains exact
literal typed prefix, pinned archive/inventory provenance and audited GEO11
7×uint64 (56-byte) source fingerprint. A noisy C candidate cannot mint that
authority. No default, no runtime changes.

Locked R17 protocol before outcomes (d73b197, file SHA256
b0a3608f1e06075563044f8eb5d57b69282d0b0fa847b6883274efed9a75c806) pins
official [GTDB R220 source](https://data.gtdb.ecogenomic.org/releases/release220/220.0/),
same gzip and decompressed source SHA and exact sorted deduplicated full
lineages as GEO11: 12,477 archaeal accessions /5,869 unique fully specified
lineages, 584,382 bacterial accessions /107,235 unique. Audit 146,379 literal
typed prefix identities with zero fingerprint collisions in these observed
archives (not universal collision-free assertion). Same three 50/25/25
family/order-group-disjoint splits with seeds110901/110907/110913, fixed
external 12,000 bacterial lineage sample seed110947. Higher ranks can overlap
between partitions by design; repeated folds and the external chart evaluations
are **not independent sample counts**. Deterministic encoders no FIT learned
entity parameters, CAL only selects predeclared variants.

Each requested rank2–7 inventory includes **all** directly observed prefixes
of that rank in current CAL/HELD/external source set; up to60 fixed queries
per depth (not limited to a small candidate list). Two tasks: full lineage
C64 read to requested observed prefix without re-encoding/decomposing query
labels during scoring; direct prefix C64 read to same known prefix. All
methods use actual retained C256-byte code plus separate56-byte source
identity and same reserved64 B global numeric metadata per chart:

- Global signed HDC prefix sum: 64D signed hash of each explicit prefix,
  additive superposition and canonical role normalization, global cosine.
- Role-separated HDC: 24D/24D/16D separate signed prefix sums for
  (domain,phylum,class)/(order,family)/(genus,species), rank-conditioned
  role read, no later roles.
- Strong explicit raw Euclidean rank-slot control: Gaussian direction of
  each literal typed prefix in rank slots8/8/8/12/12/8/8, same C64;
  requested-rank unit-slot squared Euclidean order (cosine-equivalent),
  no deeper rank slots read. This is intentionally a strong *flat typed
  source* baseline, not a geometric novelty claim.
- Hierarchical FPE role phase binding: each local role complex-plane state
  cumulative multiply `exp(i*alpha*phi(typed_token))` across literal
  observed prefix; deterministic depth-phase `exp(i*omega*(rank+1))`,
  superpose only rank components belonging to active role groups,
  canonical role normalize. Compare alpha .5 and1. No learned basis or
  per-entity parameters; no claim noncommutative operation.

Predeclared common deterministic relative L2 additive query noise
0/.05/.10/.25/.5 (source unchanged), first two 24D role swaps, first-role
complex plane pi and2pi rotations (same orthogonal perturbation across
methods). Exact expected prefix identity remains external to C.
Conservative tie-aware rank/top1/top5 and MRR, actual stable top5 exact
qualification/abstention, wrong candidates rejected, source numeric code
duplicate audit, score dimensions and logical bytes/CPU. CAL chooses
best FPE variant versus strongest simpler control using top1 across noise
.1/.25 and both modes, no held/external tune; FPE requires >2 percentage point
CAL advantage and no top5 loss, consistent held/external, before any candidate
promotion. Explicit exact indexed prefix lookup also measured as practical
source control when literal identity is already supplied; no C navigation is
necessary for that narrower task.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_gtdb_navigation experiments.knowledge_core_unification.goa_orange_reading.test_gtdb_alias_stress
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_gtdb_navigation --archaea /path/to/ar53_taxonomy_r220.tsv.gz --bacteria /path/to/bac120_taxonomy_r220.tsv.gz --output /tmp/R17_GTDB_NAVIGATION_RESULTS.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_gtdb_alias_stress --archaea /path/to/ar53_taxonomy_r220.tsv.gz --bacteria /path/to/bac120_taxonomy_r220.tsv.gz --output /tmp/R17_GTDB_ALIAS_STRESS_RESULTS.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_gtdb_authority --archaea /path/to/ar53_taxonomy_r220.tsv.gz --bacteria /path/to/bac120_taxonomy_r220.tsv.gz --output /tmp/R17_GTDB_AUTHORITY_TIMING.json
python -m experiments.knowledge_core_unification.goa_orange_reading.summarize_gtdb_navigation --main /tmp/R17_GTDB_NAVIGATION_RESULTS.json --alias /tmp/R17_GTDB_ALIAS_STRESS_RESULTS.json --authority /tmp/R17_GTDB_AUTHORITY_TIMING.json --output /tmp/R17_GTDB_NAVIGATION_SUMMARY.json
```

Actual source alias addendum separately locked ccd3d116 (file SHA256
0a118f0addf605cb87d0c8e50787320d27d340b7edda949a7c37c90795fe595f)
before its outcome: **443 archaeal and3886 bacterial** literal terminal
names repeat across typed ranks, **zero** same-depth distinct-prefix same-name
groups. In sampled held/external inventories all actual cross-rank namesakes
are nested same-chain; no different-chain pair exists there. Directed stress
384 held +192 external unordered pairs, intentionally INVALID two-candidate
mixed-rank list. All1152 wrong-depth exact source-pin requests refused.
Clean/.25/.5 noise shorter-target geometry: rank-slot read ties all576
deeper namesakes (it deliberately ignores deeper rank), role HDC and both
FPE tie384/576 and distinguish192/576 (same active role), global HDC
distinguishes all576. Longer-target all methods576/576. Under numerical
role swap, wrong-depth distractors sometimes outrank correct (e.g. FPE1
104/576 shorter and92/576 longer); exact rank/source authority still
refuses every wrong depth. This illustrates explicit scope/role distinction
and the legitimate ambiguity of projected ancestor geometry, not a valid
rank-scoped navigation failure or biological inference. No method is selected
from this addendum.

### R17 locked navigation outcome: do not promote FPE over simpler controls

5/5 new targeted tests, full reading package **73/73**. CAL selects rank slots
in five folds and role HDC in one; FPE alpha1 in all six FPE comparisons,
but FPE top1 is **8585/8640** vs selected simpler **8639/8640**, 0/6 CAL
promotion gates pass. No HELD/external selection change. Across all predeclared
methods and perturbations, **302,400** candidate query evaluations
(43,200 CAL /172,800 HELD /86,400 external), actual top5 exact qualification
257,879, abstain44,521, **1,254,121 incorrect candidate checks rejected and
0 false source acceptances**. This high abstention deliberately includes severe
numeric role swaps and pi rotations. Not a claim that pure C recovered all
facts. Exact prefix oracle5400/5400 on source, independent direct indexed
identity lookup+qualification5400/5400. Retagged unobserved aliases5392/5392
refused and5392 forged pin refusals; known wrong observed pins5400/5400,
malformed rank order5400/5400, foreign inventories90/90, eight degenerate
retags unchanged. One numeric role-HDC source code duplicate row on external
inventory, no audited exact fingerprint collisions and no false qualified
source.

Full C64 → requested literal ancestor prefix (strict top1, query only noise;
six HELD folds2160 queries per regime, three frozen chart seeds on same
external1080 queries per regime):

| Equal retained C64 method | HELD clean | HELD .25 | HELD .5 | External clean | External .25 | External .5 |
|---|---:|---:|---:|---:|---:|---:|
| Global HDC prefix sum | 2141/2160 | 2128 | 2096 | 1013/1080 | 999 | 965 |
| Role HDC prefix sum | 2126 | 2139 | 2113 | 1047 | 1051 | 1015 |
| Explicit Euclidean rank slots | **2160** | **2160** | **2151** | **1080** | **1079** | **1053** |
| Hierarchical FPE alpha .5 | 2070 | 2031 | 1939 | 988 | 967 | 879 |
| Hierarchical FPE alpha 1 | 2110 | 2104 | 2067 | 1065 | 1060 | 1011 |

Rank slots win additive disturbance in this explicit typed hierarchy. FPE1
sometimes better than role HDC on clean/moderate external full queries but
not .5, still worse than rank slots; alpha .5 compressed phases increase
confusion. Top5 exact-source qualification at .5 full HELD rank slots
2160/2160, FPE1 2155/2160; external1080/1080 vs1077/1080. Direct prefix-C
query is mostly trivial when identity representation unchanged: all methods
clean strict top1 perfect; at .5 FPE half external1047/1080 (96.9%), role HDC
and FPE1 ~99.9%. No C-only source authority.

**Adverse role disturbance:** full HELD first two roles swapped strict top1:
global HDC525/2160, rank slots309, role HDC307, FPE half292, FPE1 372;
external 67/1080,32,63,63,46 respectively. A pi rotation of first role
makes external rank slots0/1080 (top5 also0), FPE half179, FPE1 117,
role HDC145, global HDC15. Role separation is useful as a scope constraint,
not a learned correction for corrupted roles. Numeric 2pi wrap returns
all method rankings to their exact clean outcome; periodic equivalence of C
does not identify a changed typed source rank. Every rejected candidate remains
a rejection: source fingerprint/authority guard, not noisy geometry, prevents
false fact acceptance.

**Equal storage, actual work:** per observed prefix C256-byte, separate
authority56-byte. Largest external rank inventory12000, each C matrix
3,072,000 B, exact fingerprint array672,000 B, exact Python source index
structure589,912 B (source tuples/references already exist; not total RSS).
Mean external full .25 logical score coordinate bytes/query global HDC
915,584, role HDC/FPE872,229, rank slots831,864. Mean batched score CPU/query
37.4/71.0/59.3/223.1µs (global/role HDC/FPE1/rank slots), plus stable ranking
and source qualification. Exact literal source index available when query
identity already known: **14.5µs/query external**,12.6µs held including
owner pin issue/qualification, no scan needed. Exact identity and noisy cue
navigation are different tasks; do not sell C as a speedup over the former.
FPE1 source encoding summed across external chart/depth panels31.7s CPU vs
role HDC12.6s, raw slots22.3s, with no additive robustness advantage over raw
slots. Logical coordinate traffic is not measured physical memory bus/energy.

No runtime activation or new fact authority. R17 demonstrates that even when
continuous phase composition adds a legitimate geometric operator and modest
tradeoffs, explicit typed prefix structure and simple controls can be stronger
on this task. Keep role-separated exact provenance/rank identity and optional
geometry only where a genuinely continuous task demonstrates additional
benefit. Raw aggregate details are compressed
`R17_GTDB_NAVIGATION_RESULTS.json.gz`; readable summary
`R17_GTDB_NAVIGATION_SUMMARY.json`, exact index timings and actual alias
stress results adjacent. All predeclared positive/negative controls preserved.

## R18 · source-only learned local contractive PCA projection screen

Unlike fixed source coordinate selection (R13), an observed source block can
have correlated directions whose information is spread across coordinates.
R18 learns its **uncentered source-only leading covariance eigenspace**,
but does not trust numerical orthogonality or a learned similarity/rank.
The actual stored FP32 basis B is shrunk and its FP64 outward Gram
Gershgorin certificate recomputed until `||B||_2<=1`; refuse the entire view
if it cannot be certified. Then `I-B^T B` is PSD, and exact real dot residual
obeys

```
p.q = (Bp).(Bq) + p^T (I-B^T B) q
|residual| <= sqrt(||p||² - ||Bp||²) * sqrt(||q||² - ||Bq||²)
```

Actual FP32 coefficients have separately bounded transform rounding,
outward residual norms derived using conservative **lower** projected norms,
both projected and original native FP32 dot error and division/zero cutoff
explicitly bounded. See full derivation in `PROJECTION_CERTIFICATE.md`. This
is a source-side contraction screen, not using projected scores as final
scores. Every admitted candidate receives exact original source role/pair
cosines, same native sum order/rank and live authority qualification. CPU
IEEE binary32/64 only, no TF32 or unchecked approximate accumulation.
Malformed/overflow/uncertified transform or current-source violation refuses,
not a partial approximate result; caller may explicitly use direct native
fallback. No learned ranking weights or source facts.

Optional `ProjectionScreenSession.prepare_projection(..., project_roles=False)`
uses existing FP32 canonical role slabs plus learned pair basis. With
`project_roles=True` project all requested role/pair blocks under same cap,
no additional canonical copy. Allocation is deterministic **budget-only**
proportional dimension fitting, not label-, eigenspectrum- or HELD-selected
rank. Each n-row D-width projected m-rank block retains
`n*(4*m+20)+4*m*D+32` numeric bytes incl actual FP32 basis and certificate
reserve; no coordinate index arrays needed. Reference R13 energy coordinate
contains its actual selected/complement uint16 indices. Compare actual
retention under identical cap ceiling and separately charge setup/projection/
covariance scratch, basis reads, query projection output (input cue already
exists), query allocation peaks, exact source score, digest and authority
bytes. One private query projection per active block within same call and
selected runs; no dormant rows or cross-query cache. C/ZAP and native
receiver remain unchanged.

Protocol SHA a89046142abad8281942f5911e594f897390aed2c69bd87add4366c9ef291188
locked before benchmark (7ca7cf0): same cap as strongest R13 energy16 and32,
isotropic and correlated native synthetic source banks, real HAPT actor-held
181 FIT/177 HELD, independent prelocked MHEALTH acceleration-only R16
two 1056 FIT/144 CAL/144 HELD splits, full/alternating, .2/.6 top2. No held
tuning, all arms separately resident under same maximum array cap. Source
energy fraction in report is a *diagnostic proxy* computed from stored
outward full/residual norm squares, not the proof bound or a certified
fraction lower bound; individual residual norms used rigorously for pruning.
Maximum actual stored Gram certificate across every learned basis
0.9999982132198793 (all <=1).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_projection_screen
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_projection_screen --hapt /path/to/HAPT.zip --mhealth /path/to/mhealth.zip --output experiments/knowledge_core_unification/goa_orange_reading/R18_PROJECTION_RESULTS.json
```

4/4 new tests, full package **77/77** locally plus targeted rerun after final
finite-certificate guard. 36,864 adversarial conservative block intervals
(rank1/4/half/full, severe omitted residual, random/opposite/aligned vectors,
cancellation, huge/small magnitude/zero), actual stored contraction and forced
certificate failure, unsupported overflow refusal, source-revision and
foreign-view refusal with unchanged unrelated source pages, exact mixed
role masks/phase/ZAP subsets, actual native FP32 near ties, zero-only run
lazy projection and no cross-call context. **19,608/19,608** exact prepared
comparisons against 3,268 current direct oracles (22,876 total component
source-qualified reads), source identity/revisions/event hashes, exact
stock role/pair scores and weighted ranks. 19,608 live prepared consumer
qualification censuses, zero repeated score-authority accesses. No semantic
or native generation claim.

### R18 result: correlated source geometry helps exact candidate pruning, not a universal accelerator

| Same retained ceiling, HELD all-zone .2 | R13 energy16 → PCA pair rank | Mean source pair energy proxy | Exact source scoring bytes, PCA vs R13 | Median process CPU R13 → PCA |
|---|---:|---:|---:|---:|
| Correlated 512 / C256 | 16 →14 each | 44.5→94.7% | 9.2% | 2.57→1.88ms |
| Correlated 2048 / C512 | 16 →13/16/15 | 29.2→93.9% | 4.9% | 5.03→3.35ms |
| HAPT181 / C256 | 16 →12/12/11 | 44.6→82.3% | 43.6% | 2.02→1.81ms |
| MHEALTH split1 /1056 C256 | 16 →15 each | 47.6→95.0% | 36.1% | 4.08→2.58ms |
| MHEALTH split2 /1056 C256 | 16 →15 each | 47.1→95.3% | 44.2% | 2.53→2.74ms |

At HAPT cap94,504B actual PCA pairs93,764B incl9,056B basis, all .2 exact
source bytes20.3→8.8% of direct, logical score-byte proxy1.59→1.46× direct,
setup CPU12.77→12.88ms, example retained+query allocation peak139,993→135,545B.
MHEALTH cap549,504B PCA pairs548,064B incl11,616B basis; split1 source
9.1→3.3% direct, split2 7.6→3.3%, logical proxy1.87→1.80/1.82× direct,
example total retained+query allocation peak ~742.2→722.8KB. All-block
projection reduces exact source slices further (~2.3–2.4% direct MHEALTH),
but often slower than canonical+projected pairs (especially fragmented
scopes). In correlated C512/2048 synthetic low cap, pair PCA logical
score-byte proxy1.37→0.85× direct (not physical traffic), all-block0.83×;
large source-correlation benefit.

**Negative controls:** isotropic C256/512 width32 energy source10.1%
direct vs pair PCA12.2%, median CPU3.46→4.31ms. Isotropic C512 all-block
projected canonical roles can have loose residual bounds and severe .6
latency. At wider32 real caps, R13 already strong: HAPT .6 all CPU
1.57→2.43ms pair PCA despite source6.8→4.4% direct, MHEALTH split1 .2
2.38→3.64ms, split2 .2 2.54→2.65ms. Smaller16 HAPT .6 all slightly slower
and fragmented1.08×+ slower than coordinate; MHEALTH split2 low-cap
fragmented and all-zone .2/.6 both slower despite better pruning. Learned
basis setup and query transforms cost additional work; one-off preparation
not generally worthwhile. No universal CPU/working-memory/physical bus or
energy guarantee; process CPU timings measured separately resident on
shared host, operation/source byte results more stable than timing.

**Recommendation:** no broad default; source-only pair PCA contraction
is an additional optional low-cap screen where source covariance is genuinely
correlated and repeated broad scoring matters. Keep exact canonical role
screening for stronger latency incumbent and R13 energy coordinates when
source is near isotropic, wider view already strong, setup/fragmentation
dominates, or no measured amortized benefit. R08/R11 full remains the strong
larger-budget control. The mathematically safe projection may reduce exact
source reads but is not a new decoder, persistent HKB or geometry authority.
All other constraints unchanged. Detailed per-CAL/HELD/source/local/basis/
query peak/setup/one-off negative and positive results in
`R18_PROJECTION_RESULTS.json`; complete certificate proof separately.

## R19 · detached exact-read amortized plan cost advice — independent CAL gate fails

No new score variant. R19's advisory model receives declared source page
count/native payload width, selected page fraction/authorized contiguous run
fragmentation, actual query threshold, anticipated N reads and explicit
incremental memory cap including retained plus setup/query/qualification
scratch proxy. It compares previously verified direct R01, canonical R10
hybrid, R11 full slab, R13 energy16/32 with R14 fragmented/R15 explicit
very-high threshold, R18 certified pair PCA16/32. No HKB write, native
activation, score, source receipt, runtime dispatcher or learned authority.
All measured reads exact native and live qualified.

Locked protocol before outcomes (bdf818a, SHA
4a373b797cc2e86626d8a909c48c901b356d9a6e8b5e13ea12f6d2ccd2b0bb48).
Six new-seed development synthetic native source banks varying 128–2048
pages, C256/C512, isotropic/correlated/mixed source. Independent CAL three
shifted synthetic banks and both prelocked MHEALTH CAL actor panels;
HELD three more new shifted/skewed/unknown synthetic banks plus HAPT and
MHEALTH independent actor-held source windows (same pinned sources/FIT
splits, new fixed workload samples36 per real panel; not independent new
sensor corpora). Actual thresholds .2/.6/.85/.96, all/contiguous-half/
alternating-half scopes, top2. No HELD outcome fitting. Workload grid
N1/4/16/64/256 and four explicit incremental retained+scratch budgets,
actual measured setup plus N times fixed-regime score+live qualification
mean, selector and any profile charged. These grid estimates reuse the
same underlying observations; **not independent repeated query executions
or elapsed runtime**.

Simple per-arm log-ridge cost fits on development only, setup from n,D;
query+qualification from declared selected pages, D, runs, fraction and
threshold. Fixed regularization, measured dev 10/90% residual envelopes.
Optional source-only <=64 authorized source rows native pair covariance
energy probe, actual sampled bytes/one census/CPU/peak charged when invoked
(N>=16, below high threshold, feasible medium/fragmented options), even if
advice retains simple. No held/query outcomes in profile. Actual retained
cap formula plus conservative dev scratch envelope (setup peak includes
retained, query peak adds retained, both observed allocation proxies not
RSS/worst-case guarantees). Frozen dev model before CAL in f975d5f (model
SHA 8ed4ee1709f764e0a5bcb5dfa39de3830e2c9507d4f522aa49add04713f3b638).
Offline fit21.14ms, dev measurement CPU ~33.91s (research/profiling cost,
not free runtime training). Dev per-arm median relative query-fit error
16–35%, wide residual envelopes; profile not uniformly better.

Guarded candidate switches from explicit R16-like simple policy only when
predicted nominal gain >15% and conservative candidate upper cost (incl
profile/selector) below .98× simple lower cost. Compare direct/fixed-full/
fixed-hybrid/fixed-energy, same memory envelope, oracle cheapest actually
measured feasible arm. Independent CAL must improve total actual expected
CPU >=2% vs simple and best fixed on common covered workloads, zero observed
cap misses, coverage/regret not worse. **Frozen CAL decision fails** (3eb1488,
SHA b3409d4c4cd7397e2a557356e3149e9527902d3f90458c9a2af2754f4488cc81);
HELD choices hypothetical only, no tunings. `gated_advice` returns
`recommended_plan=None` and requests no profile when gate failed; explicit
simple option/predictions diagnostic only.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.goa_orange_reading.test_plan_cost_selector
# Reproduce phases in separate runs; freeze dev model and CAL gate before HELD.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_plan_cost --phase dev --output /tmp/R19_DEV_MEASUREMENTS.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_plan_cost --phase cal --mhealth /path/to/mhealth.zip --frozen-model /tmp/R19_FROZEN_DEV_MODEL.json --output /tmp/R19_CAL_MEASUREMENTS.json
python -m experiments.knowledge_core_unification.goa_orange_reading.evaluate_plan_cost --measurements /tmp/R19_CAL_MEASUREMENTS.json --model /tmp/R19_FROZEN_DEV_MODEL.json --summary /tmp/R19_CAL_GATE.json --raw /tmp/R19_CAL_WORKLOADS.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_reading.benchmark_plan_cost --phase held --hapt /path/to/HAPT.zip --mhealth /path/to/mhealth.zip --frozen-model /tmp/R19_FROZEN_DEV_MODEL.json --frozen-gate /tmp/R19_CAL_GATE.json --output /tmp/R19_HELD_MEASUREMENTS.json
python -m experiments.knowledge_core_unification.goa_orange_reading.evaluate_plan_cost --measurements /tmp/R19_HELD_MEASUREMENTS.json --model /tmp/R19_FROZEN_DEV_MODEL.json --frozen-gate /tmp/R19_CAL_GATE.json --summary /tmp/R19_HELD_SUMMARY.json --raw /tmp/R19_HELD_WORKLOADS.json
```

**2/2 new tests, 79/79 full local suite** plus targeted gate-advisory rerun.
All actual benchmark source banks unchanged, 27,216 live-qualified exact
component reads (3,888 direct references + **23,328/23,328 prepared exact
comparisons**, including10,368 HELD prepared). Zero repeated scoring
authority accesses, 27,216 consumer qualification censuses. Actual research
measurement process CPU (sum score+qual/setup/profile, not wall) DEV33.9s,
CAL51.1s, HELD77.3s; workload grid costs below are **modeled amortized totals**,
not those measured elapsed times.

| Common covered workload estimates | CAL (1140/1200) | HELD (1380/1440) |
|---|---:|---:|
| Measured-feasible oracle CPU total | 406.51s | 736.00s |
| Explicit simple policy | 491.45s | 936.08s |
| Fixed direct | 1110.67s | 1859.02s |
| Fixed full else direct | 881.23s | 1286.36s |
| Fixed hybrid else direct | 524.19s | 1176.98s |
| Fixed energy else hybrid/direct | 529.93s | 1051.74s |
| Guarded no-profile model (hypothetical) | 490.49s | 922.27s |
| Guarded profile model (hypothetical) | 490.50s | 922.33s |
| Profiled model vs simple | **−0.19%** | **−1.47%** |

CAL improves vs best fixed hybrid but fails material >=2% simple gate;
HELD improvement still below2%, no promotion. Mean oracle regret simple
25.9→24.5% CAL /38.2→34.1% HELD, p90 62.4→51.5% /116.7→102.2%;
wrong plan vs measured oracle356→340 /522→497. Only21 CAL and38 HELD
guarded switches although nominal candidate differs in234/283 workloads.
Chosen predicted cost median/p90 absolute relative error22.1%/53.1% CAL,
35.0%/69.1% shifted HELD. Actual observed cap misses0, but conservative
memory envelope excludes1260 CAL and1860 HELD arm-workloads that actually
fit sampled peaks; 60 workloads per phase abstain despite at least one
actual feasible reader. Not a guaranteed memory bound or safety approval.

Profiling was invoked30 CAL/24 HELD, 28/22 no switch; **zero final plan
choices differ from no-profile model** in either phase. Adds70/73ms process
CPU,1.868/1.573MB sampled source bytes and30/24 source censuses, all
included, plus selection CPU271/342ms (simple32/42ms). Oracle picked PCA
34 CAL/72 HELD workloads, but neither guarded model chose PCA or energy16:
its uncertainty/memory envelope cannot reliably exploit the niche source
geometry advantage. This is a cost-selector negative, not a refutation of
R18's exact low-rank source pruning result.

Concrete HELD decisions: shifted synthetic192-page alternating/.2, N16,
cap557,056B explicit hybrid238.3ms expected vs model direct65.9ms,
oracle energy32 45.6ms (model improves but still not optimum). Adverse
MHEALTH split2 alternating/.2, N256, cap6,553,600B explicit energy32
=oracle1087.6ms vs model full1335.5ms (+22.8%), profile charged. Same
fragmented full-view misprediction appeared on CAL, so no HELD adaptation.
Across common coverage, source-score workload traffic model vs simple
~−34.8MB CAL/−12.1MB HELD but local logical matrix traffic **+150.9MB/
+87.8MB**, setup source +11.25/+7.39MB and extra profile bytes, same
source/qualifier hash traffic. These are expected logical operation-byte
sums over repeated workload grid, not physical bus/RSS or energy gain.

**Conclusion:** retain explicit R16 workload guidance and direct exact
fallback. R19 makes tradeoffs and measured uncertainty inspectable but
does not justify learned plan dispatch or automatic profiling; do not
infer a threshold, source truth or current activation from a cost model.
Use `PLAN_COST_GUIDANCE.md`, no automatic default, no hardware-universal
timing claim. Raw measured source/query/setup/memory results in
`R19_{DEV,CAL,HELD}_MEASUREMENTS.json`, dev model, frozen CAL gate,
HELD summary and compressed per-workload estimates
`R19_{CAL,HELD}_WORKLOADS.json.gz`; reproducible evaluator and tests.

## R20 — exact serialized nearby-query anchor interaction

A caller may explicitly issue a short sequence of local 64D cues over a
current source session. Anchor raw FP32 dot products and stock norms are
retained **only inside that batch** for the selected role/zone scope.
The outward Cauchy–Schwarz delta bound includes source/query norms and
native FP32 rounding, denominator changes and zero-cutoff behavior.
It is an upper screen only: every admitted final score is recomputed by
the original exact native scorer. The first request exhaustively scores
its selected scope; later requests must stay within that authorized
scope or the entire batch refuses before scanning. Each actual C, role,
zone, threshold, chart/phase and ZAP activation remains separately
qualified, as does each exact emitted source. No graph traversal,
cross-call geometry/currentness cache or changed runtime decoder.

The prelocked R20 protocol and held panels (HAPT and two independent
MHEALTH splits, plus isotropic/correlated synthetic sources) yielded
13,056 exact reads across direct, anchor, energy16/32 and PCA16/32
(10,880 comparisons, 2,176 direct); 14/14 out-of-scope refusals.
Adversarial tests exercised 21,504 conservative raw-dot bounds, near ties,
large reversed cues, masks, phase and activation drift, stale sources,
and cap checks. Full reading suite: 84/84 tests. Anchor memory (actual
retained logical arrays): 18.5KB HAPT, 102.5KB MHEALTH, and 198.8KB on
2,048 C512 synthetic pages, roughly 19% of energy16. All modeled working
caps satisfied; allocation peaks measured separately, not RSS.

Nearby all-zone subsequent exact-source slices were 0.7–10.5% of direct,
including exhaustive initialization total was 14–38%; fragmented total
24.5–62.6%. Cold logical traffic including preparation was 29.5–71.7%
of direct for nearby all zones, 40.3–96% fragmented; reversed cues rose
to 118–128%. This proxy is not physical memory-bus or energy metrology;
authority hash traffic is accounted separately. The optimized norm
kernel is outward-equivalent to the original certificate and was
checked against 12,288 source rows; the initial partial original-kernel
benchmark is preserved rather than misrepresented as a full run.

Illustrative cold median CPU sequence groups in milliseconds:

| Source / nearby all | Direct | Anchor | Best prepared cold | Best prepared warm |
|---|---:|---:|---:|---:|
| Isotropic 512 C256 | 596.9 | 72.7 | 88.4 | 60.8 |
| Isotropic 2048 C512 | 1184.5 | 187.0 | 509.1 | 407.8 |
| Correlated 2048 C512 | 1001.3 | 205.4 | 130.9 | 50.7 |
| HAPT | 65.6 | 25.6 | 24.6 | 16.3 |
| MHEALTH split 1 | 305.4 | 120.5 | 93.8 | 44.2 |
| MHEALTH split 2 | 336.8 | 133.9 | 92.3 | 43.3 |

These are measured local CPU samples, not hardware-universal estimates.
Prepared paths explicitly fallback to direct where the actual role mask
changes outside their prepared contract. R20 is a useful low-memory
nearby sequence option (especially isotropic large banks), but
exhaustive initialization and reversed/fragmented trajectories can
erase benefit. Strong already-prepared readers are faster on much of
the real source data. No automatic dispatch or default.

A separately prelocked grouped-qualification follow-on used the same
actual activation pin groups across all six arms, preserving the
individual exact results. 2,400/2,400 exact reads; 336 actual grouped
censuses instead of 2,400 individual diagnostics (-86%); qualification
hash bytes 1,830,912 vs 4,706,304 (-61.1%), CPU 172 vs835ms (ordered
local diagnostics, not randomized timing). Nearby same-pin whole-zone
groups benefited most; reversed and mask-drift reads still require more
unique page hashes. Existing `qualify_results` performs full live census
and all unique winner hashes, no authority shortcut; consumers must
requalify if currentness is uncertain. Default remains per-item.

See `ANCHOR_DELTA_CERTIFICATE.md`, `R20_REPEATED_INTERACTION_PROTOCOL.json`,
`R20_REPEATED_INTERACTION_RESULTS.json`, summary and
`R20_GROUPED_QUALIFICATION_{PROTOCOL,RESULTS}.json`. Benchmarks and
tests are reproducible; physical semantic or free-generation learning
is not established.

## R21 — bounded multi-anchor delta envelope, piecewise local cognition

R21 keeps at most two or four exact stock-dot snapshots inside one
explicit serialized caller sequence, under the same retained ceiling
as energy16. Every current block bound is the minimum of valid
conservative R20 bounds. Refresh only on the exact original full
role/zone scope, and only under the frozen measured-survival/drift
policy; it exhaustively scans the actual current request and may emit
that scan's exact scores. Subsequent final ranks are recomputed by the
stock scorer. FIFO drops an old snapshot before refresh if capped.
No dormant source touches, cross-call cache, changed activation,
decoder or source authority. See MULTI_ANCHOR_CERTIFICATE.md.

Locked tests: 45,696/45,696 exact reads (5,712 direct, 39,984
comparisons) across seven synthetic/HAPT/participant-disjoint MHEALTH
source panels and seven sequence regimes. 10,752 direct numerical
min-bound checks; cap/scope/empty/stale and receipt-pin controls.
Full reading suite at that stage 86/86. All 392 representative
working-allocation samples passed the declared working envelope;
source currentness independently qualified in all arms. Same actual
activation groups: 440 grouped censuses vs 5,712 individual diagnostics
per arm, group qualification hashes 2,480,128 B vs 8,873,984 B
individual emitted-receipt payload hash volume. No bypass.

Median across seven source panels, relative to single-anchor R20:

| Regime | 2-anchor exact source slices | 2-anchor cold logical proxy | 2-anchor cold CPU | 4-anchor cold CPU |
|---|---:|---:|---:|---:|
| Nearby all | 100% | 100% | 105% | 109% |
| Nearby fragmented | 100% | 100% | 127% | 116% |
| Generic reversed large | 158% | 157% | 181% | 226% |
| Mask/phase drift | 100% | 100% | 110% | 119% |
| Piecewise two | 42.8% | 64.1% | 70.1% | 60.8% |
| Piecewise four | 69.7% | 82.6% | 71.4% | 74.4% |
| Alternating two | 45.0% | 75.5% | 55.4% | 66.6% |

Two snapshots use at most39.1% of energy16 retained ceiling, four at
most78.3%; C512/2048 page peaks397,504 and795,008B. In the 2-state
regimes, the four-anchor policy actually retains only two. The adverse
reversed sequence caused328 additional refreshes per policy and
288/208 evictions; this is a genuine policy failure, not a basis for a
HELD retune. Piecewise-two/alternating each refresh40 times over40
sequences, piecewise-four120, with all source initialization, query
probes and snapshot writes charged. CPU measurements are local,
fixed-order and noisy, not hardware-universal; logical proxy is not
physical memory-bus or energy metrology.

On HAPT piecewise-two, R20 136.6ms cold vs R21-2 114ms, but wider
PCA32 48ms; on independent MHEALTH split2, R20 386.6ms vs R21-2
270.9ms / R21-4 235ms, already available equal-cap PCA16 102.7ms.
Prepared screens also win most generic large drift cases. R21 is an
optional low-retained-memory piecewise/returning alignment operator,
**not** an automatic refresh policy for arbitrary FPE trajectories.
R20 remains simpler for nearby cues; larger-cap/strong prepared
comparators are explicit. Raw locked results, summary and runner:
R21_MULTI_ANCHOR_{PROTOCOL,RESULTS,SUMMARY}.json and
benchmark_multi_anchor_interaction.py.

## R22 — exact projected spherical-cap anchor

The raw-dot anchor can exploit sign and direction, not merely chord
distance. Decompose the actual FP32 cue q into t*a+r relative to the
actual anchor a, where t is finite FP64 and the residual's parallel
leakage is explicitly bounded. The source's perpendicular norm is
certified from its stock FP32 dot interval with a and outward source
norm. The resulting spherical upper envelope is rigorous under the
existing CPU FP32 contract, including native current norm denominator,
zero cutoff and rounding. Every final hit is still scored from original
source data by the stock scorer. No retained basis/extra source arrays,
cross-call source cache, changed role/ZAP/phase or source authority.
See ORTHOGONAL_ANCHOR_CERTIFICATE.md for the full derivation.

Locked direct numerical panel (3,072 source rows per regime):

| Cue regime | Chord mean upper−true | Orthogonal mean upper−true |
|---|---:|---:|
| Same | .000051 | .000051 |
| Nearby | .017550 | .014911 |
| Exact reverse | .998505 | .000051 |
| Near reverse | .998468 | .014167 |
| Independent | .921776 | .737493 |
| Zero | 0 | 0 |

18,432 microbench rows, plus 61,440 certified adversarial row bounds
and 61,440 independent chord fallback checks on tiny/zero anchors,
with native near-tie/nextafter threshold/top-k and source mutation
tests. Full suite89/89. Fallback only to independently certified
chord when geometry is degenerate; no unsupported bound used.

27,200/27,200 exact held reads: 2,720 direct +24,480 comparisons across
seven independent synthetic/HAPT/MHEALTH source panels, ten sequence
regimes, ten arms. Each R22 arm evaluates13,193,148 certified block
rows (zero fallback needed on actual native unit-role sources; raw
adversarial tests exercise fallback). Actual per-item source and
activation pins exactly matched, grouped qualification660 vs2720
individual diagnostic censuses per arm, qualifier hashes1,817,600B vs
4,348,928B. All700 representative working-peak samples fit the
declared envelope. R22 retains exactly the same R20 source arrays
(max198,752B at C512/2048, at most19.6% energy16 cap); query work and
local screen traffic charged separately.

Median seven-panel ratios to R20:

| Actual native cue regime | Orthogonal source slices | Cold logical proxy | Orthogonal cold CPU | Min(chord,orthogonal) cold proxy |
|---|---:|---:|---:|---:|
| Nearby all | 98.9% | 103.9% | 140.1% | 142.8% |
| Generic reversed large | 97.3% | 99.8% | 108.8% | 110.4% |
| Mask/phase drift | 95.3% | 100.7% | 103.6% | 111.2% |
| Exact all-role negation | 88.9% | 104.0% | 110.8% | 142.6% |
| Near all-role negation | 85.0% | 101.2% | 120.5% | 139.0% |
| Mixed-role reversal | 25.2% | 48.0% | 69.7% | 65.3% |

The stock interaction blocks of an all-role sign change are not all
reversed and R20 can already be selective in aggregate; a tighter
single-block bound does not imply a proportionate complete-reader gain.
Generic FPE phase drift remains a negative. Mixed-role reversal is the
clear niche: HAPT 60.7→45.1ms cold, source slices24%; MHEALTH split1
298.7→109.8ms, split2 260.2→126.9ms, slices21.6/19.3%; equal-cap
PCA16 still wins those MHEALTH sequences (91.3/105.0ms). Orthogonal
alone won equal-cap cold3/7 mixed-reversal panels; min won1/7, with
higher local traffic. The minimum mode is mathematically never looser
than chord, but the traffic/execution cost can erase the benefit.
Measured local fixed-order CPU, not hardware universal; logical proxy
is not physical memory-bus or energy measure. No default. Explicit
selective orientation use only, not a learned semantic claim.

Raw locked results, policy, summary and benchmark:
R22_ORTHOGONAL_ANCHOR_{PROTOCOL,RESULTS,SUMMARY}.json and
benchmark_orthogonal_anchor.py.

## R23 — exact contiguous authorized slab threshold envelope

Fixed 16/64-row groups within each actual selected zone retain the
extrema of stock anchor dots and norms, and use an outward chord or
orthogonal upper. Signed division uses the appropriate current
denominator extremum, includes zero if native cutoff may apply,
and rejects only on strict actual caller threshold, never guessed
top-k. Surviving rows go through the original exact R20/R22
per-row certificate and stock scorer. No dormant source/role access,
row reordering, new source reads at build or source authority from
group metadata. See SLAB_ANCHOR_CERTIFICATE.md.

17,280/17,280 exact held reads:1,920 direct,15,360 comparisons, across
7 panels, 8 regimes and 9 arms. 11,520 orthogonal numerical
group-row bounds +23,040 independent chord fallback checks on
tiny/zero anchors, native ties/subnormal/cutoff and explicit dormant
row trace; full92/92 tests. All504 representative working-allocation
samples pass. Each arm300 actual pin-group full censuses vs1920
individual diagnostics; group qualification3,908,608B vs43,031,552B
individual emitted-receipt source hashes (includes complete
threshold queries). All source scoring bytes and exact receipts
unchanged relative to the matching row-bound control in these panels.

At most23.0% energy16 retained ceiling for slab16,21.4% slab64
(R20/R22 at most19.6%). Summary build charges all reductions and
abs temporary read/write36B/row/block, source-derived arrays and
index metadata, group scan and surviving mapping bytes, explicit
false survivor row diagnostic reads. No physical traffic/RSS claim.

Median across seven panels relative to matching R20 chord or R22
orthogonal row-only reader:

| Regime / group | Groups rejected | Local screen traffic | Cold logical proxy | Cold CPU |
|---|---:|---:|---:|---:|
| Nearby broad .2 / chord16 | 0% | 113.9% | 120.3% | 135.1% |
| Nearby high .6 / chord16 | 17.6% | 97.0% | 110.9% | 140.2% |
| Nearby very high .85 / chord16 | 83.2% | 29.4% | 79.5% | 153.4% |
| Fragmented high .6 / chord16 | 17.6% | 96.8% | 114.3% | 137.3% |
| Generic drift high / chord16 | 3.4% | 112.1% | 109.3% | 88.8% |
| Mixed-role reversal high / orth16 | 94.8% | 19.6% | 82.3% | 115.1% |
| Mixed-role reversal high / orth64 | 80.6% | 33.7% | 84.1% | 98.5% |

CPU is measured local fixed-order and noisy, not universal; lower
logical bytes are not proof of speed/energy. At isotropic C512/2048,
nearby .6 orth64 pruned96% groups and retained only7% row-screen
traffic, cold logical77%, cold CPU53% matching R22. But correlated
512 nearby .6 only5% groups rejected by size16; MHEALTH and HAPT
nearby .6 mostly failed to amortize setup. R23's most specific held
win is reduced logical local traffic at a deliberately selective
threshold/mixed-role reversal (which need not preserve semantic
coverage). Mixed-role orth16 false survivors median100% of all
remaining groups (every remaining row upper below threshold), exposing
loose independent extrema across different rows. No general
performance promotion. R24 can examine joint per-row signed sums
to preserve correlation rather than combining independent extrema.
Raw locked protocol/results/summary and benchmark:
R23_SLAB_ENVELOPE_{PROTOCOL,RESULTS,SUMMARY}.json,
benchmark_slab_anchor.py.

## R24 — same-row signed joint group support

R23's independent block extrema can belong to distinct rows and be
very loose. R24 stores outward group maxima of actual same-row
signed sums of clipped literal stock anchor-dot/stock-denominator
ratios. Bounded actual query projection sign and scale, residual
norm, stock denominator-ratio drift, dot/division rounding and
group source-norm maxima certify current score transfer. No
assumption about true unit norm or pair polarity. Compact26
patterns are eligible only if independently measured current block
signs match; full94 supports all active masks/signs. Matrix build
uses exact binary incidence and a conservative uniform FP64
accumulation error applied after group max; outward FP32 storage.
Joint-first strict actual threshold, independent R23 on surviving
groups only, original R22 per-row and exact native scorer.
See JOINT_SIGNED_GROUP_CERTIFICATE.md.

Component counterexample: independent upper≈1 with per-row actual
joint maximum .5; joint certified upper<.501. Numerical adversarial
checks cover >18,000 valid group-row bounds and >10,000 independent
fallback rows, near ties/subnormal/zero/invalid denominator and
unsupported compact signs. Native cap precheck, actual dormant
trace, source revision/phase/activation/role pins and complete
threshold-set controls. Full96/96 tests, 16,800/16,800 exact held
reads (1,680 direct,15,120 comparisons), 7 panels/7 regimes/10 arms.
All490 representative working samples pass. Each arm280 actual
pin-group censuses vs1,680 per-item, qualifier hashes3,894,272B vs
43,111,424B. Source scoring bytes matched the same-resolution R23
control in every panel; this is a local-screen reduction, not a
new source read or source authority.

Seven-panel median relative to matching R23 orthogonal slab:

| Regime / group | R23→R24 groups rejected | Local traffic | Cold logical proxy | Cold CPU |
|---|---:|---:|---:|---:|
| Nearby broad / compact16 | 0→6.9% | 103.0% | 164.6% | 137.1% |
| Nearby high .6 / compact16 | 17.7→86.2% | 85.9% | 168.3% | 110.1% |
| Nearby high .6 / compact64 | 25.0→57.4% | 77.5% | 162.0% | 134.7% |
| Very high / compact64 | 33.7→87.5% | 91.7% | 165.3% | 125.6% |
| Fragmented high / compact16 | 17.6→86.1% | 87.9% | 187.1% | 112.8% |
| Generic drift / compact64 | 2.3→6.2% | 100.9% | 134.7% | 91.5% |
| Mixed-role reverse / compact16 | 94.8→100% | 54.9% | 197.9% | 74.1% |
| Mixed-role reverse / compact64 | 80.6→100% | 18.0% | 183.7% | 106.1% |

Compact64 actual total group metadata <=R23 slab16 on6/7 panels,
full64 on2/7. In C512/2048 source the actual metadata bytes are
R23 slab16 24,768, compact64 13,524, full64 24,060; retained total
still <=28.1% energy16 cap for all arms. Synthetic correlated
512 nearby .6 compact16 1→86% group rejection/local23%,
C512/2048 12→90%/local20%. Actual HAPT and MHEALTH nearby .6
improvement much smaller (HAPT33→38%; MHEALTH18→23%/11→11%),
so cannot generalize synthetic correlation. Mixed-role high
true joint logic removes nearly every false survivor; compact64
median false survivor fraction0, versus R23 median100% for
remaining groups in prior panel.

Build is the barrier: compact26 padded matrix multiply/accumulate
count6,056,544 per regime across the seven source panels; full94
21,896,736. Full64 never improves the above valid nearby/reversal
pattern decisions, and compact falls back for median54.5% of
generic large-drift groups (full0%, little additional pruning).
Repeated12-item cold logical traffic 1.3–2.5× same-resolution R23
even when local screening improves; CPU mixed. These are local
fixed-order measurements and explicit array/operation logical
proxies, not physical memory-bus or energy. No default. Actual
serialized request pattern inventory (R25) may reduce setup without
changing geometry; this work establishes the need, not success.

Raw locked protocol/results/summary and benchmark:
R24_JOINT_SIGNED_GROUP_{PROTOCOL,RESULTS,SUMMARY}.json,
benchmark_joint_signed_group.py.

## R25 — bounded actual serialized request pattern inventory

Instead of prebuilding 26/94 signed patterns, inventory only actual
independently measured query block signs from the explicit current
caller request list, after whole-scope/activation/phase validation and
before source block scan. Deterministic first feasible at most2/8
patterns under cap, build only selected pattern maxima and required
source ratio metadata. No source score/outcome or future adaptive query
assumption. Unsupported/tiny/omitted actual pattern uses R23 fallback.
The scorer recomputes all actual query interactions; extra preflight
stock transforms/norms/dots/conversions/pattern descriptor work and
CPU charged, no retained query cache. See
REQUEST_PATTERN_INVENTORY_CERTIFICATE.md.

43,200/43,200 exact reads across 7 source panels, 12 arms, short
12-request and long48-request explicit sequences. 3,600 direct,
39,600 comparisons, complete-threshold/pin parity. Full99/99 tests,
all924 representative working samples pass. Each arm400 actual
pin-group censuses vs3,600 individual diagnostics, qualifier hashes
4,127,744B vs45,247,488B emitted-source hashes. Pattern cap and actual
budget fallback tested, including base-only0 patterns and one-pattern
budget, singleton later roles, empty/foreign/stale, no cross-call
inventory state. No query transform reused by score.

Inventory64-8 median actual pattern count: nearby/fragmented1 both
short/long; mixed-role sign reversal5 short,8 long; generic large
drift8 distinct short (7.5 selected; omitted4.5%),30 distinct long
(8 selected; omitted66%). Inventory64-2 omits45.5/48.9% of mixed
short/long,63.6/88.3% generic short/long. Every omitted request
takes exact existing R23 fallback. Nearby one-pattern inventory
reduces matrix padded MACs to3.8% compact26, but group build
logical proxy only to74.8% because source-block ratio/interval work
dominates. Actual group metadata71.3% compact64, <=R23 slab16 on
all7 source panels (max retained <=22.8% energy16 cap for
inventory64-8, <=25.6% inventory16-8). Preflight actual query
interaction count equals scorer's stock interaction count in held
sequences (duplicated, not silently cached); median preflight CPU
~1–3.4% inventory64-8 total, larger in some fragmented/reversal cases.

Seven-panel median cold logical score proxy (inventory64-8):

| Actual caller sequence | vs R24 compact64 | vs R23 slab64 |
|---|---:|---:|
| Short nearby .6 | 93.0% | 154.0% |
| Short very high .85 | 92.4% | 152.8% |
| Short fragmented .6 | 92.7% | 166.8% |
| Short mixed-role reversal | 93.8% | 167.6% |
| Long nearby .6 | 99.6% | 118.3% |
| Long fragmented .6 | 99.4% | 130.7% |
| Long generic drift | 100.4% | 113.6% |
| Long mixed-role reversal | 100.1% | 164.0% |

Actual CPU mixed and noisy, no universal timing. Short nearby .6
median CPU119.6% R24; long nearby104.0%; long mixed112.6%.
HAPT long inventory preflight worsens logical proxy1.07–1.18×
R24; strong equal-cap R13/R18 generally win real nearby/drift.
MHEALTH split1 long mixed inventory64-8 won equal-cap sampled cold
latency but still1.5× matching R23 logical proxy; no generalized
promotion. One-pattern setup is materially leaner in metadata/MACs,
not enough for broad end-to-end benefit because fixed interval setup
and duplicated preflight remain. R26 targets exact fused setup, not
another learned geometry. No default. Raw locked protocol/results/
summary and runner:
R25_REQUEST_PATTERN_INVENTORY_{PROTOCOL,RESULTS,SUMMARY}.json,
benchmark_request_pattern_inventory.py.

## R26 — fused exact signed-nominal setup kernel

Targeted optimization of R25/R24 setup only. Use one nominal
clipped FP64 literal stock anchor quotient per block and a signed
incidence matrix (-1/0/+1), with a conservative bounded
clipped-division error and FP64 accumulation margin applied after
actual same-row group maximum, then outward FP32. Reuse
quotient/denominator buffers; preserve source ratio/Xmax/validity
bitwise. Same actual pattern digest/metadata, source, role/phase/
activation, threshold, R24 transfer and R23/R22 refinement, and
original exact stock final score. Old interval/binary builder
remains independent reference. See FUSED_SIGNED_BUILD_CERTIFICATE.md.

Independent alternating-order setup microbench (three seeds, 512/2048
source rows, five repeated build timings each, 16,080 exact
longdouble same-row group-pattern oracle maxima, old/fused stored
outward maxima bitwise identical):

| Actual pattern count | Fused CPU | Traced peak | Audited build operation bytes | Matrix MAC count |
|---|---:|---:|---:|---:|
| 1 | 60.7% | 33.6% | 61.0% | 50% |
| 5 | 59.9% | 41.1% | 62.1% | 50% |
| 8 | 74.9% | 45.8% | 63.0% | 50% |
| 26 | 64.1% | 63.2% | 67.3% | 50% |
| 94 | 70.8% | 83.0% | 77.3% | 50% |

Same retained metadata. Matched array pass audit counts old/fused
312/210 B per row/block plus row assembly/input48/8B, matrix and
group output costs; older logical proxy retained independently for
comparability. No physical memory-bus or system RSS inference.

23,040/23,040 exact held short12/long48 reads (2,880 direct,
20,160 comparisons), 150 matched old/fused actual serialized
pattern inventories with exact digest/metadata/requests, every
source score byte and local screen byte unchanged. Complete
threshold sets and source/activation/role/phase pins matched.
6,432 further independent longdouble test oracle maxima;
full101/101 tests and 504/504 sampled working envelope checks.
Each of8 arms350 full actual pin-group censuses vs2,880 individual
diagnostics, qualifier hashes3,993,600B vs43,805,696B source receipt
hash volume. No source qualification shortcut.

Median across seven panels relative to exact R25 old builder,
cold full logical proxy uses audited joint build operation bytes
for both variants (legacy-style proxy ratio separately retained):

| Regime | Fused build CPU | Cold audited proxy | Cold legacy proxy | Cold total CPU |
|---|---:|---:|---:|---:|
| Short nearby broad | 78.8% | 84.3% | 88.3% | 114.2% |
| Short nearby .6 | 65.7% | 83.5% | 87.5% | 96.5% |
| Short fragmented .6 | 86.0% | 81.1% | 85.3% | 93.7% |
| Short generic drift | 67.9% | 89.4% | 92.6% | 98.5% |
| Short mixed-role reversal | 89.2% | 80.5% | 84.7% | 95.7% |
| Long nearby .6 | 73.7% | 92.5% | 95.0% | 104.6% |
| Long generic drift | 63.3% | 96.4% | 97.7% | 98.2% |
| Long mixed-role reversal | 42.7% | 85.9% | 89.7% | 58.8% |

Local fixed-order full-sequence CPU is noisy. In long mixed-role
MHEALTH, fused measured196/188ms vs old483/675ms and won equal-cap
cold4/7 panels (warm2/7), but actual setup mean2.18→.93ms and
5.7→.8ms explains only a tiny portion of those differences;
the unchanged group/row path also varied greatly. Do not attribute
whole-reader 2.5–3.6× samples to the setup kernel. The alternating-order microbench is the meaningful isolated CPU evidence.
HAPT real nearby and drift still favors R20 or prepared R13/R18,
and fused joint setup-inclusive audited logical bytes often exceed
simpler R23 (e.g. HAPT long nearby1.46×, long mixed2.0×).
R26 is the preferred *experimental setup kernel when R25 inventory
is explicitly selected*, not a reason to default-dispatch joint
group geometry, or claim semantic/physical benefit.

Raw locked protocol/results/summary/runner:
R26_FUSED_SIGNED_BUILD_{PROTOCOL,RESULTS,SUMMARY}.json,
benchmark_fused_signed_build.py.

## R27 — combined local source-cell and shared packed-model uncertainty

Independent detached numeric combination of G109–G114 triangular
target-cell directed-score bounds and GEO41 nested model precision.
For fixed actual query x and current explicit source cells, bound
shared coefficient error on target pair differences
|y_j−y_i| and |y_j²−y_i²| over outward normalized cell boxes, not
just independent score radius. Strict combined lower score gap
>0 against every actual available competitor certifies numeric
winner. Independent combined interval remains a safe weaker
fallback. Missing facets stay full simplex, wholly unavailable
candidate prevents certificate, no fact/readout/source authority,
no change native C/ZAP. See JOINT_SOURCE_MODEL_CERTIFICATE.md.

Nonanticipating policy chooses current model plane (up to3 columns)
or source round (up to8 facets) by estimated ambiguous-bound
reduction per command+payload byte. All round decisions before
actual child disclosure, exact source/model replay; full resident
425B nested model always charged, unique and repeated plane reads
separate. Same cell bit quota as fixed16/8 progressive and
one-shot fixed16 bulk; direct full FP64 reference. This is a
detached producer experiment, not actual HKB I/O.

13,824 ordered-pair numerical test bounds including arbitrary
coefficient-box corners, 144 rational center oracle audits, exact
near ties, missing/unavailable, wire replay and nonanticipation;
full105/105 suite with pinned G109/GEO41 dependencies. Existing
fast-bound kernel may warn about intermediate stationary divide
overflow for tiny coefficients; clipped finite supports and
outward margins verified by those tests. No unsupported result.

Actual controlled WISDM G113 source shards (12 reused panels,
FIT/SEL model selection, independent CAL/HELD actors; not fresh
independent model evidence). 1,920 numeric outcomes plus24
whole-unavailable controls (24/24 refused), 298,896 source/pair
bound checks +25,272 model radius checks, zero false strict numeric
wins. 8/12 selected FIT models converged (remaining finite fitted
coefficients retained as numeric reference). Actual observed pair
matches are separate from exact score-winner parity: HELD
full original reference33/72 paired matches.

HELD full observed:

| Arm | Cap4 cert/72 | Cap8 cert/72 | Cap8 model read B | Cap8 cell bits | Cap8 transport B (no duplicate final archive) | Cap8 CPU ms |
|---|---:|---:|---:|---:|---:|---:|
| Fixed16 bulk | 6 | 57 | 425 |1144 |627.6 |15.8 |
| Fixed16 source adaptive |42|72|425|553.3|1047.5|161.1 |
| Fixed8 source adaptive |35|59|269|626.5|974.3|185.4 |
| Joint model/source |40|72|276.8|596.4|949.5|188.3 |

Shared uncertainty matters: fixed8 cap8 cert59/72 vs independent
combined intervals24/72; joint72/72 vs independent24/72.
Joint cap8 compared fixed16-adaptive gives same strict coverage
and reference pair33/72 with model read−34.9%, transport−9.4%,
cell bits+7.8%; 54/72 queries remain all8, no all16, mean0.43
model rounds. But bulk16 sends fewer actual bytes and far lower
CPU despite lower coverage (57/72). Direct normalized FP64
score median .057ms, full model1248B + normalized target payload
(average1144B); compressed staged source/model transfers trade
bytes for substantial local compute, not a latency victory.
Total proxy including final cell archive separate (cap8 bulk628B,
fixed16-adaptive1229B, joint1136B). Repeated model decode charged
joint398B at cap8; cap4 joint343B unique/1784B repeated due
additional refinements, still only40/72 vs fixed16 42/72.

All CAL/HELD missing-one-facet-per-candidate cases uncertified
(0/48,0/72 each cap/arm). Joint wastes all425B model and
~3494B repeated decode plus source quota when missing geometry
remains ambiguous. Explicit unknown candidate also prevents
certificate. No fake completion or semantic/natural-language
claim. Policy is an optional numeric research result, not a
runtime default. R28 hybrid coarse bulk initialization can address
stepwise command overhead without relaxing strict numeric proof.

Dependencies pinned at publisher c8249789256481878f2c84ef1d188cbebb213d10
with file hashes in R27_JOINT_SOURCE_MODEL_PROTOCOL.json. Raw
results/summary and runner:
R27_JOINT_SOURCE_MODEL_{PROTOCOL,RESULTS,SUMMARY}.json,
benchmark_joint_source_model.py.

## R28 — CAL-selected coarse source prefix + joint refinement

Actual compact depth1/2/3 source triangle packets received and decoded
before any adaptive round, their logical bits counted toward identical
source quota. Then exact R27 combined source/model certificate and
actual current ambiguity policy, source round8/16. Initial complete
packet inventory and incremental wire replay exact; unavailable facets
never disclosed, unavailable whole candidate refuses. Transport counts
initial packet + incremental source/model control + unique model planes,
final cell archive separate (not duplicate full bulk). Actual initial
producer encoding and receiver decoding, incremental encode/decode,
model decode and online CPU measured. No source/HKB/native authority.
See HYBRID_SOURCE_PREFIX_CERTIFICATE.md.

Independent CAL lock committed BEFORE HELD (7f3045a,
selection SHA e33b07d15a8d2ce4691269419e3ac6fe66b2ef06e39e55ef20b1fe2e0550367e).
Nine coarse policy candidates and four strong controls, max strict
CAL coverage then min actual transport, median online CPU, lexical
tie. Both caps selected joint depth3 + source round8. CAL cap8
48/48 at532.1B vs fixed16 adaptive48/48 969.5B and full bulk16
44/48 627.6B; cap4 selected39/48 at542.1B vs fixed16-adaptive41/48
957.1B, explicit lower coverage tradeoff. HELD evaluated only locked
hybrid and controls, all12 FIT/SEL model digests match CAL prior
to HELD target load; no retuning.

1,248 CAL and1,440 HELD numerical outcomes +12/12 whole-unavailable
controls refused. 415,560 score/gap +35,100 model-radius checks,
zero false strict numeric winners. Full107/107 tests, exact initial
prefix+round replay, same-prefix nonanticipation/cap/missing tests.
Prior G113 actor-held data reused, not fresh learning evidence.

HELD full observed cap8:

| Policy | Strict numeric cert /72 | Actual transport B | Model read B | Mean source bits | Median online CPU ms |
|---|---:|---:|---:|---:|---:|
| Fixed16 bulk |57|627.6|425|1144|15.8|
| Fixed16 progressive |72|1047.5|425|553.3|154.6|
| Fixed8 progressive |59|974.3|269|626.5|172.3|
| R27 joint step |72|949.5|276.8|596.4|171.9|
| **Locked hybrid** |**72**|**612.1**|**276.8**|619.7|66.2|

Hybrid initial429 bits/119.2B packet, later214.5B source round
commands, transport−35.5% vs joint step and−2.5% vs full bulk
while recovering all15 additional numeric winners missed by bulk.
Same exact reference paired actual matches33/72; independent
combined certificate24/72 vs shared72/72. Model precision reads
same joint-step mean276.8B, resident425B. Optional final archive
total788.8B vs joint-step1135.7B. CPU−61.5% vs step in measured
local experiment, but full bulk still≈4.2× faster and direct fully
observed FP64 numeric score≈.052ms (1248B model, mean1144B
normalized target data). Not hardware-universal/physical latency.

Cap4 hybrid37/72, vs fixed16 adaptive42/72 and joint step40/72;
transport617.8B vs respective1004.2/956.9B, bulk6/72 556.1B.
This is a coverage tradeoff, not universal dominance. All
missing-one-facet variants0/72 each cap/arm; hybrid transport
857.2/1485.8B vs joint1103.5/1732.3B but still spends all425B
model and almost/all source cap with no certificate. Whole
unavailable candidate controls avoid initial packet and refuse.
R29 constructive irreducible missing-geometry witness is a
candidate to stop unnecessary refinements; no missing facts
inferred. R28 is a useful detached numeric transport/coverage
research operator at cap8, not native/default. Raw locked CAL
results/selection, HELD results/summary, runner:
R28_HYBRID_{CAL_RESULTS,CAL_SELECTION,HELD_RESULTS,SUMMARY}.json,
benchmark_hybrid_source_prefix.py.
