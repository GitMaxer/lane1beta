# HMCE2 · VSA 2.0 / Stage 1 — typed microzone fibres

**Status: detached research.** This package is not imported by Flat, does not alter production defaults, and is not an authoritative knowledge store. Baseline: main `e21f0cb24a883749340c5f1c8e00e31f7bf3786c`; branch merge `1466a388693949fa81d573f4146b23086faf61aa`. Existing Wave 2–6 sources and history remain intact. The several VSA 2.0 research tracks are co-designed, so these contracts are provisional, not replacements for other researchers' designs.

## Representation

- Reuse the pinned HMCE `schema.LABELS` order (8 families × 8 labels). There are 64 distinct *category axes*, not 64 interchangeable coordinates. A `Typed64` observation contains a separately observed integer level `0..63`, a local simplex occupancy `w`, a reliability estimate and a boolean known mask per axis. The level is NOT inferred from the categorical evidence, nor is reliability factual authorization. A matrix observes one level per known axis; it is not a dense 64×64×K store. Multiple occurrences may occupy different levels in memory.
- Triangle K=3: vertices represent `-1`, explicit `0`, `+1`, and barycentric weights encode relative occupancy, including the interior. Neutral, opposing mixed evidence, centroid and unknown are distinct. These are normalized proportions, not arbitrary independently varying triangle side lengths. `cue64()` exports only expected signed polarity, plus mask; it deliberately loses levels/shape.
- K=5/7: ordered anchors permit finer regions. Compare regular, ordinal cosine and contiguous hierarchical regional contrast bases (Helmert, weighted DCT, weighted partition basis). All have a zero-sum subspace orthonormal basis; ordinal/region scales are positive, deterministic, invertible when all contrasts are present. These alternatives are geometry hypotheses; anchor semantics and acquisition need joint calibration.
- `256D = [64,4]`, `512D = [64,8]` category-local blocks: ordered slots `[level/63, reliability, contrast0, contrast1, ...]`. Unused slots zero. With float32 and a packed 64-bit mask, payload is 1032 or 2056 bytes (excluding schema/version, IDs and source receipts). The exact 256D block prefix of 512D preserves category order, mask and level. K=3 is fully represented in 256D; K=5/7 need 512D for full contrast coordinates. Full decode is numerically reversible within float32 tolerance; compressed decode is a simplex approximation. `Geometry.key` pins label order/vertex count/topology; schema ID and width must accompany serialized bytes.

Formula per observed axis: `h = (w @ B) * s`, where `B.T @ B = I`, columns sum to zero. At width W, keep the first `min(K-1, W/64-2)` contrasts. `rebin` performs explicitly lossy linear mass transport to fewer ordered anchors, preserving expected polarity and mask, not fine occupancy.

## Learning and readout

1. `fit`: groups declared by the training interface contribute equally after within-group duplicate elimination. Require independent-group support per facet; average geometry, round mean level onto the lattice. This learns candidate attractors, not the geometry basis or source truth. Group names do not authenticate independence.
2. `MemoryBank`: one nested array of candidate prototypes, masked distance on overlapping facets with a query coverage penalty; abstain for no overlap, low coverage, large distance, or ambiguous margins. Coarse 256D / exhaustive 512D / 256→512 cascade; the latter retains boundary ties, then reranks up to top-k (or more when tied). No guarantee that the coarse shortlist contains the correct identity. Reliability is transported, not multiplied into factual authority. Resident Python/NumPy memory has object/array overhead beyond the binary payload.
3. `readout`: bounded nonnegative per-category resonance, known overlap, 8-family coverage and optional SDR top-k with boundary ties retained. Proposal interface for semantic router and MESH, not current runtime MESH, not token logits. It can exceed nominal SDR budget on exact boundary tie; actual fixed-budget policy must be co-designed. D1–D7 channel semantics and event-qualified native credit are not changed. The 8 category families are NOT 7 dendritic channels.
4. `live_read`: invoke the existing `microfield.read_frame.read_memory` with original grounded cues and candidate shortlist only for its receipt. UKC and Atlas are reread, not copied into a second authority ledger. Geometry may suggest wrong identity or abstain; source version, groups, unit, interval, conflicts, revocations and identity authority remain separate. `execution_permitted=False` throughout. `Typed64.from_microfield` accepts live/SYNARCH geometry only with independently supplied, matching levels and reliability; no fabricated level from source status.

## Reproduction (CPU, detached)

From repository root, Linux/bash (the test environment lacks PyTorch):

```bash
export PYTHONPATH=experiments/knowledge_core_unification/vendored_frontier:experiments/relational_fiber:experiments/multidimensional_knowledge/fabric:experiments/multidimensional_knowledge/fabric/integrated:experiments/knowledge_core_unification/core:experiments/hmce/typed_atlas:experiments/hmce/ukc_bridge:.
export OPENBLAS_NUM_THREADS=1
python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_microzones.test_microzones experiments.knowledge_core_unification.microfield.test_microfield
python -m experiments.knowledge_core_unification.hmce.vsa2_microzones.benchmark --out /tmp/hmce2-vsa2-results.json
```

Synthetic benchmark seeds 8311/8317, 48 candidates (24 matched-polarity pairs), 4 declared training groups per identity, two held samples per identity in each of light / sparse-noisy regimes, 24 synthetic OOD queries per seed. Two experiments: separate input generation by K for topology comparisons within K; matched 7-anchor source rebinned to K=3/5/7 for cross-resolution comparisons. Fixed thresholds (`min_margin=.003`, `min_facets=4`, coverage `.5`, max score `.4`, top-k=8); no post-hoc held-query tuning. `benchmark.py` reports all numerators, denominators, codec error, exact prefix, anchor adjacency, constructed nullspace collisions, shortlist coverage, abstentions, wrong candidates and coarse/fine comparison counts. Wall clock is informational only; fewer fine comparisons are not necessarily lower elapsed time.

## Next shared stage

- Jointly pin acquisition of levels, dimensional semantics and source/group witnesses; replace the synthetic observations with actual source-qualified stream A receipts (no expected target in live cue).
- Learn category-specific contrast order/metric under disjoint observations, version the transform, prevent train/test leakage, and test frozen metric portability vs reference. Compare equal byte budgets including metadata and binary16/quantized variants. Do not equate wider encoding with exponentially larger learned knowledge.
- Share the candidate routing contract with 256D/512D HKB and semantic router research. Evaluate misses of cascades and ambiguous cases before setting routing thresholds. Candidate recall and source-validated correctness are separate outcomes.
- Native qualification: matched stock vs proposal vs scrambled-mask/width-control runs in the exact Flat source, two seeds; log D1–D7 physical event qualification, MESH SDR response, retention, readout, acquisition and rollback. Preserve native credit gating and all existing disabled experimental hooks. No native readout or GPU claim from this detached stage. Wave 6 was preserved as source but not requalified; incomplete prior raw run was not promoted into this experiment.
