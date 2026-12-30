# VSA 2.0 Stage 4 — Adaptive Role Binding & Metabolic Hyperdimensional Resonance

**Detached Stream A numerical/structural experiment. No activation of Flat,
MESH, dendritic readout, HMCE2 or HKB memory.** Continues Stage 3 and
[SYNARCH #114](https://github.com/GitMaxer/lane1beta/issues/114#issuecomment-8235374115).

## 1. Four independent notions of dimensionality

- **Mathematical/ambient computational width:** stock observation/cue and
  chart coordinates have width 64. Stage 4 bundle width is 256 or 512 real
  coefficients. Neither width creates a category or proves intrinsic
  geometric dimension.
- **Geometric dimension:** a single triadic microzone has three
  nonnegative barycentric coordinates summing to one, so two continuous
  affine degrees of freedom. Existing microfield geometry stores 2D
  planar coordinates plus known mask for each of the 64 typed facets
  (up to 128 continuous product-space degrees if independent). Missing
  facets are not fabricated zeros; levels are separate discrete ordinals.
  Correlations can reduce intrinsic dimension. A 64-coordinate numerical
  chart is not equivalent to the product of those 64 triangles.
- **Inventory:** IDs, categories, revisions, roles and levels are
  address/topology/evidence metadata, not extra continuous axes. An
  arbitrary count of spaces can coexist at fixed ambient width, with
  nonconstant search and storage cost.
- **Physical access:** normalized resource policy selects allowable
  operations; time, resource costs and mathematical distances are
  different quantities. No joules inferred from distance or codec width.

`metric_geometry.dimension_report` estimates fit-only numerical rank,
95%-energy rank and participation ratio (sum eigenvalues squared divided
by sum squared eigenvalues) and measures held reconstruction residual
by the frozen fit basis. This is a linear geometry diagnostic, not a
guaranteed intrinsic manifold/topological dimension estimator. No
projection/truncation of live atlas or stored content is performed. Show
the same rank-six data in 64/256/512 widths using isometric embeddings,
and a triadic simplex with rank two.

## 2. Euclidean and constrained movement metrics

Squared L2: d²(a,b) = sum((a_i-b_i)²). It preserves the ranking of
nonnegative Euclidean distances but is not a metric in its own right.
Do not square an ambiguity *difference* threshold or use squared distance
in a triangle inequality. Keep square roots where actual length, metric
scale or fitted relative radius is required.

`Catalog.route` now caches immutable scope-specific chart centers and
circumscribed radii by current refs (derived only, excluded from M digest).
Compute all coarse squared displacements with vectorized einsum, avoid
sqrt except at numerical boundaries, and preserve the original exact
evaluation cap, exact chart projection, relative-radius scoring, ambiguity,
ties and status. Derived cache refreshes when routing refs change and on
publication. Complexity still O(KD) coarse scan, not constant-in-catalog.

`pairwise_sq` uses translated blocked Gram identity
d² = ||a||² + ||b||² - 2 a·b. A shared origin reduces large offset loss;
roundoff-sensitive pairs are recomputed by direct differences in bounded
chunks, rather than blindly clipping a negative/near-zero Gram result.
Stage 3 fit graph now calls this kernel; its kth neighbor radius/median
and held calibration keep their original units. Pairwise output is
O(NM), arithmetic O(NMD), matrix block and N<=2048 limits are explicit.
Report old direct blocked and raw Gram timings, numerical errors,
nearest-index parity, and catastrophic cancellation stress pairs.
Actual native performance may differ.

`movement_cost` models L1 as sequential axis travel and Linf as
simultaneous axis travel; optional positive per-axis speed normalizes
each displacement to time units. L2/L2² are reported separately.
Do not simply switch a learned ellipsoid from L2 to another geometry
because ATP fell; different metrics need separate source-qualified
calibration. No physical motor or energy claim is made.

## 3. Learned role binding layout (not semantic role discovery)

Stage 3 arbitrary overlapping dense 64D subspaces required repeated
condition/SVD solves. Stage 4 learns *placement* of externally witnessed
ordered role paths from independently declared fit coactivation episodes.
Observed group/source digests are disjoint across fit/cal; inferred and
duplicate evidence is rejected. For each width H, eligible fit episodes
have <=H/64 payloads, even repeated paths (which count as failures).
Construct weighted coactivation conflicts between distinct role paths,
deterministically solve weighted DSATUR plus bounded coordinate descent,
freeze candidate slot placement, then measure independent CAL collision-
free coverage (>=90%, at least 8 eligible groups). A width with insufficient
calibration is unqualified. Held scheduling groups never tune placement.
Unknown paths, repetitions in one bundle and collisions refuse; no
target labels or coordinates tune the graph. The 256 and 512 layouts may
differ. The policy picks the smallest qualified width that fits every
requested subspace and resource ceiling; does not silently drop entries.

This uses distributed orthogonal Hadamard columns, not geometric semantic
axes. Let H be 256 or 512 and Q_H an orthonormal Walsh-Hadamard matrix.
A learned slot s selects 64 columns; within-slot signed permutations
determined by identity/context/episode/ordered role path are reversible.
Encode z_k into the selected block of a coefficient vector, superpose,
then y = Q_H c. Decode with self-inverse normalized FWHT, O(H log H),
extract the selected coefficients and invert the key permutation.
Distinct slots are orthogonal -> no cross-talk in exact arithmetic.
No dense per-segment inverse or per-entry stored coordinate payload.
Identity is still explicitly indexed in metadata; this is not emergent
content-addressable recall and no exponential capacity increase.
Unconstrained flat packing is a strong, simpler baseline; fixed hash and
static round-robin role placement are also measured. Role coactivation
training learns structure, not the meaning/name of a role or arbitrary
new semantic transforms. Stage 2's learned paired semantic operators
remain separate; no duplicate factual authority.

Layouts are immutable, versioned and qualified on fresh fit/cal groups.
New installation uses expected-digest CAS and rejects provenance replay.
Each appended segment binds exact layout revision/SHA, chart revision/SHA,
key and source receipts. A new layout never reinterprets old segments.
A cache holds chart object/digest and installed layout digest only (no
recovered coordinate vector). Append performs observed reconstruction
gate ambient L2<=1e-8, atomic capacity/provenance checks; checksum restore
verifies sequence, uniqueness and layout support. Unauthenticated local
checksums/group claims do not prove source truth. Not a concurrent lock
or durable distributed transaction. Old Stage 3 Grounding remains readable
with its original decoder; no automatic migration or conversion of HKB
level/barycentric or HMCE2 reliability/contrast codecs.

## 4. Metabolic policy and candidate readout contract

Explicit normalized reserve r and burden b in [0,1], design thresholds:
- r<.25 or b>.75 -> no hyperdimensional read/admission (0 ceiling).
- otherwise r<.65 or b>.35 -> 256 maximum.
- otherwise 512 maximum.

This is an experimental monotonic resource policy, not fitted native
metabolism or measured energy savings. Only ATP and adenosine are used;
ACh, NE, DA, 5-HT are *not* claimed integrated. The native adapter derives
r from mean actual zone_atp relative to the measured reference and b as
clipped excess mean zone_ado relative to reference (fixed numerical
one-unit scale). No normalization is learned or claimed biological.
A stored 512D bundle remains 512D. If metabolism no longer permits it,
read explicitly returns deferred_metabolic_budget with no coordinates.
Do not invent a lossy 256D representation or change knowledge identity.
At the original budget the historical answer recovers.

`resonant_navigation` separates current cue, full known typing/microzone
sidecar, acquired candidate, inferred candidate, measured-policy
metadata, explicit dimension labels and read status. With zero ceiling
it defers navigation too; real chart routing thresholds remain unchanged.
No HKB Event/Fact, synaptic write, MESH firing or native readout is
performed. A future adapter must pass such evidence through the shared
A/B read-frame and native causal validation.

## 5. Experiments and prior native result

Stage 3 full [CI 52852872603](https://github.com/GitMaxer/lane1beta/actions/runs/52852872603)
passed, including actual input-only Flat (merge source b18bafa6b21996556c874326461d990b5438b98c,
head ad4a8165). GPT2 tokenizer SHA checks passed. Each arm admitted zero
new charts and **0/64 correct held positive queries**, all unknown.
Stock64 nearest centroid / nearest fit 12/64 / 9/64; fixed ordered64
21/64 / 14/64; scrambled64 17/64 / 14/64. Each arm routed 0/16 held
contrast. This is a negative native-semantic result, not a success in
understanding. The full repo Tests and UKC Smoke were also green.

Stage 4 local run commands (same single-thread PYTHONPATH as CI):
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
M=experiments.knowledge_core_unification.hmce.vsa2_projector
python -m unittest -v "$M.test_resonance"
python -m "$M.resonance_benchmark" --seeds 2061 2062 2063 --out vsa2-resonance-held.json
python -m "$M.native_resonance_probe" --assets /path/to/verified/gpt2-parent --out vsa2-native-resonance.json
```

Exploratory seed 2057, contracts 2058/2059, held seeds 2061–2063.
The structural graph has six authored ordered role paths: easy groups
one path from each of three pair families, wide groups all six.
Two easy combinations withheld in test; training graph and roles
are favorable hand-authored structure, not native semantic evidence.
New episode payloads separately drawn from labeled-hidden synthetic
atlas neighborhoods. Controls: static hash, static round-robin,
unconstrained per-episode flat pack (no stable role-placement
constraint; capacity reference), previous Stage3 conditioned decoder
on same acquired coordinates; also cached numeric pseudoinverse
control, which may be faster but uses dense derived matrices. Timing
comparisons must state scope: full read vs full read, cached numeric
full-segment vs FWHT full-segment, not equal per-key latency. Report
actual persistent bytes and derived cache bytes. Correct/abstain,
historical layout revision retention, wrong ordered-key queries,
energy-induced deferral and recovery, checksums and test denominators.

Native Stage 4 follow-up uses actual disposable Flat stock BPE/VSA
input features for fit/held rank diagnostics, and actual zone ATP/Ado
arrays with temporary .5 scale and +.5 adenosine intervention. Only the
detached policy receives this state with fixed authored coactivation
layout and fixed role requests. Restore the targeted tensors exactly,
check directly stored other chemistry tensors and physical clocks.
This is not a full native-state digest, physical learning or energy
measurement; even a causal change in detached policy does not prove a
native cognitive effect. Actual outputs must come from its own CI.

## Stage 4 local evidence (2026-12-31, single-thread CPU)

68/68 pinned-overlay contracts passed. Main held panel, seeds 2061–2063:
- 3072/3072 nearest-index agreement with direct blocked distance (1024x64
  points per seed, 1024 squared pairwise distances per point). Median
  matched speedup 8.36x (median direct 91.75 ms, stable Gram 11.08 ms).
  Raw Gram is faster (5.87 ms) but gives 18174 nonself zero/negative
  pairs in the large-offset stress case, versus zero after the stable
  correction. Near absolute error zero; stress relative error <=6e-16.
- Full scalar vs cached/squared atlas routing: 840/840 exact result
  parity (including abstentions), M unchanged, median matched 4.26x
  (117.37 vs 28.29 ms per 280 queries). This is parity, not accuracy.
- Rank-six embedded observations: numeric and 95%-energy rank six in
  64/256/512 ambient coordinates; simplex rank two. No truncation.
- 144/144 role requests allocated at high reserve (72/72 in 256/512);
  72 deferred under low ceiling. Main static round-robin and flat
  packing achieved the same allocation; fixed hash covered 46/144.
- 63/63 newly acquired coordinates recovered (27 in 256, 36 in 512),
  max absolute error 2.11e-15, wrong ordered-key queries 0/63 accepted,
  63/63 old coordinates retained after layout revision and snapshot.
  Stage 3 baseline also recovered 63/63. Low: 27 readable, 36 deferred;
  rest: 63 deferred; high after rest: 63 recovered. No native writes.
- Full per-key read vs Stage 3 repeated SVD, matched median speedups
  33.44x (256), 139.75x (512). A precomputed dense pseudoinverse is
  faster for *numeric full-segment decode* (256: .052 vs .677 ms/3
  segments; 512: .141 vs .704 ms/2 segments), but caches 4,325,376
  bytes per seed. Not comparable to full per-key latency. Payload
  14336 bytes vs flat 10752, so no claimed compression or capacity gain;
  snapshot ~76.8 kB. Batch per-segment inverse and cached catalog
  integrity remain future optimizations.

Follow-up allocation stress (frozen algorithm; independent seeds
2071–2073): four authored conflicting pairs with randomized opaque
role names and held coactivation combinations. Learned and round-robin
both cover 180/180 requests, but learned selects 120/60 (256/512)
vs static 40/140, or 61440 vs 81920 allocated coordinates (-25%).
Unconstrained flat packing achieves the same minimum as learned;
fixed hash covers 63/180. Low ceiling: 120 allocated, 60 deferred.
The improvement is stable role placement over the static control,
not semantic role discovery or measured physical energy reduction.
Reproduce:
```bash
python -m "$M.resonance_benchmark" --stress-only --seeds 2071 2072 2073 --out vsa2-role-stress.json
```
Timing is machine-specific, with the CPU thread limit above. None of
these synthetic structural/memory results reverses the negative Stage
3 native input-only semantic qualification; native Stage 4 CI remains
a separate experiment.
