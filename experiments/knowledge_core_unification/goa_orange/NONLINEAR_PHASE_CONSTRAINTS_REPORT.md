# CSA34 — bounded nonlinear phase conjunction refinement

Component only. No HKB state/authority, graph, native runtime or decoder modifications.

## Mechanism and safe boundary

A caller supplies explicit affine phase maps into 32 unit-complex planes (or bounded arbitrary phase basis), fixed reference phases, nonnegative normalized plane weights, and threshold inequalities for mean cosine resonance. A constraint may compare two role charts: fold their difference into a common-source affine basis before evaluating periodic cosine. Reuse G81 `_cos_interval` and G85 conservative phase-image scale padding (including wrap, near-simplex arithmetic and original operands). The independent control preserves each role's own exact local affine phase interval and subtracts independent intervals for cross-role phase differences; all controls use the **same** source cell and bit budget, same map and predicates.

For one admissible product of simplex triangles, lower/upper resonance bounds prove conjunction ALL when every predicate passes for the entire domain; NONE when any predicate fails for the entire domain. Otherwise, subdivide one selected facet's exact dyadic barycentric triangle into four children, each admissible. Select largest weighted phase-width variation, deterministic breadth-first frontier. Subdivision does not obtain an observation, choose a guessed source point or increase encoded precision. Cover invariant: nodes = 1+4*splits and leaves = 1+3*splits, all leaves partition the original product domain. A global decision requires **every** leaf resolved identically; if both all- and none-certified subdomains appear, or any unresolved leaf remains at cap, abstain. Node caps 1/17/65, per-facet depth extension <=16 (all exact dyadic binary coordinates), no extrapolation/default action. Unit tests include incompatible nonlinear cosine neighborhoods proven impossible only after subdivision, exact shared-source cancellation, periodic-wrap comparison against G85, random source-domain samples and complete leaf accounting. No inference of actual target truth or verified target identity.

## Real actual-source benchmark

MHEALTH UCI 10.24432/C5TW22 archive SHA `16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0`; PAMAP2 UCI 10.24432/C5NW2H SHA `6c2282b5b52775cd0588d450d10a315260c94fa3228b9fe453f48c47fda106f4`. Previous MULTICHART_ACQUISITION and CYCLE_SYNC reports document extraction and creator attribution. Actual synchronized accelerometer views and explicit same actor/time-window pairing, no independent truth claim. Six fresh seeds each; one prespecified rotating source role per seed, two targets (all three source roles represented twice per dataset), 12 cases. FIT/CAL/HELD actors disjoint (5/2/3 and 4/2/2); FIT also excludes four/three whole activity contexts. Fixed source softmax-simplex geometry and FIT-only ridge affine target maps shared by all methods. FIT reference phase queries via circular mean of actual FIT target chart projections, fixed 32 random Fourier planes bandwidth .30 turns/sqrt(d), thresholds from FIT mapped scores only. Four predetermined conjunction tasks: opposed target-role resonance, high relative plus high role resonance, low relative plus high role resonance, both role scores high. Independent CAL held comparison after source prediction commitments; no CAL/HELD target tuning. Exact full mapped source point is numerical oracle; actual target chart phase/threshold computed only after opening hash-pinned target audit files.

1,248 real held source-window instances ×4 conjunctions ×3 cell depths ×4 methods/caps = **59,904 decisions** (1,152 summary rows), zero false strict decisions against full mapped-coordinate oracle. Complete exact source predictions, status commitments and group/split manifests in compressed artifact.

Omitted whole activity strict coverage (ALL or NONE):

| Dataset | bits | independent phase intervals | common source root | cap17 | cap65 | cap65 actual errors |
|---|---:|---:|---:|---:|---:|---:|
| MHEALTH | 16 | 0/1152 | 0/1152 | 0/1152 | 12/1152 | 0 |
| MHEALTH | 32 | 429/1152 | 463/1152 | 538/1152 | 600/1152 | 10 |
| MHEALTH | 48 | 838/1152 | 865/1152 | 915/1152 | 952/1152 | 40 |
| PAMAP2 | 16 | 67/576 | 67/576 | 89/576 | 99/576 | 0 |
| PAMAP2 | 32 | 217/576 | 243/576 | 270/576 | 293/576 | 22 |
| PAMAP2 | 48 | 434/576 | 466/576 | 485/576 | 491/576 | 86 |

32-bit subdivision adds 137/1152 MHEALTH and 50/576 PAMAP2 strict decisions beyond common-source root; 48-bit adds 87/1152 and 25/576. Actual full learned-map vs target threshold conjunction disagree 100/1152 MHEALTH and 121/576 PAMAP2 omitted instances. Increased geometric certifiability additionally serves actual errors rather than establishing factual accuracy: root 32-bit errors5/10 -> cap65 10/22; 48-bit root29/78 -> cap65 40/86. Coarse 16-bit cells are often too broad even at cap65. No default nonlinear phase refinement for all queries; use root shared support first; explicit bounded budget only where resolving an ambiguous geometric predicate is worth its cost.

## Resource cost and numerical variants

At 32 bits omitted activity mean nodes 33.81 MHEALTH/34.19 PAMAP2 at cap65 (vs root1); mean component query latency 3.815/4.206ms vs root.272/.273ms (~14-15x). Cap17 9.95/9.84 mean nodes and 1.247/1.322ms; cap65 peak unresolved frontier 49 nodes, 17,248B numerical payload (vertices, width, depth). 48-bit source reduces average nodes 13.51/11.05 and cap65 mean latency 1.788/1.647ms. Source full coordinate64B vs cell2/4/6B; model1536B + phase maps, source Fourier map, reference phases, predicate query/weights11,520B. Prepared conjunction coefficient/pad/etc arrays ~7.7KB; four-child temporary vertex-phase tensor up to24,576B and extrema/children arrays additional. Counts are numerical array payloads, not Python RSS, device energy, HKB read or native latency.

Predeclared diagnostic on fixed eight evenly spaced source rows per case (never actual target audit), all tasks/precisions/caps: 3,456 matched variant rows. Cache each parent facet's exact phase extrema and recompute only the split facet. All 3,456/3,456 original status/node/split/leaf counts identical. At cap65 mean recompute4.510ms vs cached3.076ms (~1.47x); maximum frontier payload17,248B vs217,952B (12.64x). Thus cache is optional only within explicit memory budget, not default. Active predicate-only facet-width selection barely changes nodes (34.337→34.330 mean cap65) and identical total strict decisions576/1152, slower4.571ms; do not promote. Variants remain numerical, no cached HKB permissions.

## Reproduction

```
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_nonlinear_phase_constraints --mhealth /path/mhealth.zip --pamap-descriptors /path/goa-sync-descriptors.json --shards /path/csa34 > csa34.json
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_phase_subdivision_variants --shards /path/csa34 > csa34v.json
```

Complete compressed result summaries and source/target split manifests included. No raw datasets or native feature evidence included.
192/192 complete atlas tests passed locally.
