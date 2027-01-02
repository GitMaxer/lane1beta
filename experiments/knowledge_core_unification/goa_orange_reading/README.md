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
