# CAM Phase XXVIII — Separately normalized native DHT temporal successor channel

Research only, parent XXVII 8864d26c0c7e738bc5bb2302118528601dc1492d. XXVII found all actual witnessed .45 temporal contributions masked under native max fusion with .9 association, strict and no-temporal final graph identical. This phase implements an explicit separately normalized directed transition channel inside native DHT PPR, without replacing the graph or injecting answer candidates.

## Scientific rationale
- [Human temporal graph learning and successor representation](https://pmc.ncbi.nlm.nih.gov/articles/PMC11540853/) (Nature 2024): measured hippocampal-entorhinal prediction geometry emerged after experienced sequence graph.
- [Learning produces an orthogonalized state machine](https://pmc.ncbi.nlm.nih.gov/articles/PMC11964937/) (Nature 2025): latent contexts and transitions separate aliased observations; no substitute CSCG/HMM used here.
- [Constructing future behavior via composition and replay](https://www.nature.com/articles/s41593-025-01908-3) and [space as latent sequence](https://pmc.ncbi.nlm.nih.gov/articles/PMC11290523/) motivate separating actual observed sequence paths from general association.
- [Compressive hippocampo-neocortical retrieval](https://pmc.ncbi.nlm.nih.gov/articles/PMC13447824/) (Spens & Burgess, UCL, 2026) motivates future selective detail storage and reconstruction; no LLM adoption.
- [HippoRAG 2](https://proceedings.mlr.press/v267/gutierrez25a.html): retain actual associative PPR path, no LLM in the native graph.

## Model / native integration
Actual Phase XXVII strict temporal receipt is bound to unique still-resident actual DHT owner and observed query chronology, validated bound slot address and native owner trace, rechecked before every scope. An observed earlier i→later j contributes directed temporal edge. No edge is reconstructed for missing or evicted predecessor/successor; no reverse causal assumption. Given native normalized association transition A and temporal transition T (observed successor, or absorbing self if not evidenced/resident/eligible):
```
P_lambda = (1-lambda) A + lambda T
p_{t+1} = (1-alpha) p0 + alpha P_lambda^T p_t
```
Native seed, ranking, scores, iterations, damping alpha=.85 and active version eligibility remain. Explicit scope coefficient λ=0 returns native exactly; λ=.5 blended; λ=1 pure temporal. Separate query horizon h=1 for actual next transition, h=15 for longer replay-style propagation (stationary terminal mass should not be mistaken for next-hop ranking). Concept paths not claimed as temporal; suppressed in explicit nonzero mode. On pure temporal path every edge is actual witnessed adjacency; no unknown step hallucinated. Scope verifies full graph bank unchanged. Association candidate preservation measured separately.

## Actual fixture study
Distinct fixture RNG seeds train (11,23,37), development (41,67), test (71,83,97); both interleaved and contiguous observed trajectory presentations per seed. Same synthetic task families across seeds, not disjoint semantic or unseen trajectory generalization. 16 actual training fixtures, 96 observed resident predecessor edges. Each actual resident episode is used as native seed, evaluate both horizons and native/zero/mixed/pure modes (128 addresses ×2 horizons×4 = 1024 native PPR queries); no correct next value supplied to query. Query intent/horizon and mixture specified without test-driven fitting. Independently recompute graph recurrence from actual native adjacency and separate observed temporal channel, compare every native score at reported precision. 256 exact zero mixture/native parity comparisons. Pure channel 192 actual witnessed nonempty paths, 64 terminal pure queries preserve source only; 2 capacity-one DHT actual eviction controls have no temporal edge and pure queries do not invent continuation.

| Split / horizon | Native top1 / top3 | Mixed top1 / top3 | Pure top1 / top3 | Cases with observed successor |
|---|---:|---:|---:|---:|
| Train 1 | 0 / 15 | 36 / 36 | 36 / 36 | 36 |
| Dev 1 | 0 / 10 | 24 / 24 | 24 / 24 | 24 |
| Test 1 | 0 / 13 | 36 / 36 | 36 / 36 | 36 |
| Train 15 | 0 / 10 | 7 / 31 | 12 / 36 | 36 |
| Dev 15 | 0 / 5 | 4 / 20 | 8 / 24 | 24 |
| Test 15 | 0 / 5 | 7 / 31 | 12 / 36 | 36 |

Actual known next-hop address top1 **96/96 for both mixed and pure at one iteration**, native 0/96 (native rank includes seed; no relabeling). Native top3 38/96 at one iteration vs 96/96. At horizon15 native top3 20/96 vs mixed 82/96, pure 96/96; native top1 0, mixed18, pure32. This is retrieval of an actually acquired transition, not prediction of unwitnessed events. Blend retains 74.2% of native top3 set at h1 vs pure 32.8%, at h15 56.5% vs 42.4%; set overlap is a preservation proxy not semantic correctness. Explicit next-query blend is sensible when both association and sequence matter, pure when ordered traversal is requested; default native unaffected. No evidence of language improvement, G3, online generalization or production release.

## Artifacts
- `cam_phase28_typed_successor_2026-12-28.json.gz`: lossless raw trace, SHA256 `08249b729006198de98996518bb66064665da8d8d683b09e486974fc29621975`.
- `cam_phase28_typed_successor_audit_2026-12-28.json`: independent audit, SHA256 `4d0a145d3b2d6b765d5aee62d68c3a898216c17d0b120006abea9ced89e847ca`.
- Runtime source SHA256 `1eedb8d5aaa9d3918fa573261474c2144f9b40ef61b89fc3618e70205cd841ce`.
- Reproduce separate splits: `python -m tools.probes.cam_native_phase28 --split train --out /tmp/phase28train.json`, `python -m tools.probes.cam_native_phase28 --split dev test --out /tmp/phase28reserve.json`; `python -m tools.probes.cam_phase28_audit --inputs /tmp/phase28train.json /tmp/phase28reserve.json --out /tmp/phase28audit.json --merged /tmp/phase28merged.json`.
- Next: actual resident packed episodic bank, exact lossless materialization and observable native read/physical/query behavior.
- CPU contract suite + CAM **3255 passed, 8 skipped, 15 subtests passed** (274.84 s); NightLab/native generation seam **1007 passed** (75.05 s), overlapping groups.
