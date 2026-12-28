# CAM Phase XXVII — Typed temporal contribution at actual native DHT store

Research only, parent e2f5121050b23afaf4a95132c246e3c86bd2e137. Earlier Phase XXI distinguished real caller-attested chronology from insertion order at native CA3 SWR. Phase XXVI graph traversal filtered active versions, but valid paths were association paths, not necessarily actual temporal transitions. Phase XXVII introduces explicit observed temporal predecessor admission at actual native DHT storage. It does **not** make a world causal statement or change native default.

## Research and model
- [Human hippocampal and entorhinal neurons encode temporal structure of experience](https://pmc.ncbi.nlm.nih.gov/articles/PMC11540853/) (Nature 2024): observed sequence graph and predictive representations motivate distinguishing experience order from storage order.
- [Learning produces an orthogonalized state machine in hippocampus](https://pmc.ncbi.nlm.nih.gov/articles/PMC11964937/) (Nature 2025, Janelia): latent context disambiguates similar sensory observations; CSCG inspiration only, no replacement of native model.
- [Constructing future behavior through composition and replay](https://www.nature.com/articles/s41593-025-01908-3) (Nature Neuroscience 2025): reusable compositional states and replay.
- [Human hippocampal ripples coordinate planning sequences](https://www.nature.com/articles/s41593-026-02291-3) (2026): coordinated planning sequences; do not infer real causal paths from simple associative DHT links.
- [Temporal GraphRAG](https://arxiv.org/abs/2510.13590) (preprint): represent temporally distinct observations/edges; explicit metadata, not language-extracted truth.

Scoped `dht_chronology_trial` binds to actual Phase XXI exact owner and caller-declared trajectory, records real terminal store receipt. For current native DHT stored address j, choose previous resident address i only when actual observed source and lineage equal, step(j)=step(i)+1, prev_tick(j)=tick(i), increasing unique actual clocks, no conflicts. Actual DHT `link_episodes(i,j,weight=.45)` unchanged, with native reverse ASSOCIATION .3825; reverse is not asserted as reverse causal chronology. Native similar-code and concept edges unaffected. Legacy-observe records existing previous insertion contribution without changing it; provenance-only records only real observed predecessor; no-temporal excludes this contribution alone. Association fusion remains native max:
```
W_ij = max(W_ij, w_temporal, w_similarity, w_concept)
```
Thus even real temporal evidence might be masked by a stronger association. The scope verifies actual resulting link and records selected source, proven source, actual forward/reverse graph weight and other candidate associations; no retroattestation. DHT eviction has independent capacity: predecessor must be live, not inferred from archived replay episode or numeric ID.

## Actual experiment
Three seeds × interleaved versus contiguous explicitly declared eight-presentation trajectories × four arms (default, legacy-observe, provenance-only, no-temporal). Matched within-order origin, exact actual query receipts and physical clocks, training updates, native episode bank/slot/address and concept hashes. Current default vs legacy observation matches all recorded fields except added receipts. Independently exact archived parent current native default matches actual resident bank/graph, PPR, physical clock and training across six fixture/ordering controls.

| Order | Legacy contributions | Legacy witnessed / unsupported | Strict contributions | Strict witnessed / unsupported |
|---|---:|---:|---:|---:|
| interleaved | 21 | 0 / 21 | 18 | 18 / 0 |
| contiguous | 21 | 18 / 3 | 18 | 18 / 0 |

All 36 strict actual proven temporal contributions vs 24 unsupported legacy contributions (42 legacy total). One additional actual disposable capacity-1 DHT trial writes eight physical terminal episodes with actual native evictions; no predecessor remained resident, all eight strict temporal admissions empty. Resident final address 7 alone, no fabricated links.

## The negative result is the important one
Provenance-only and no-temporal yield **identical actual final graph and PPR in all six fixtures**. True observed transition links already have stronger native concept / similarity associations (mean direct weight .9 on true next pairs); native max fusion masks the new .45 physical temporal contribution. Relative to legacy the strict/no-temporal graph changes 10 directed graph weights interleaved and 6 contiguous; 16 and 24 actual PPR rows change, respectively. True next (explicit declared observed successor) top3 diagnostic per order: interleaved 6/18 legacy vs 6/18 strict and no-temporal (MRR .1481→.1296); contiguous 0/18 legacy vs 4/18 strict/no-temporal (MRR .0→.1019). **No independent benefit of strict temporal information in max-fused PPR.** Provenance integrity is proven, accuracy improvement is not. Next build an explicit separately normalized temporal transition channel attached to native PPR (typed forward edges, no missing successor reconstruction), with matched pure association / blend / temporal query mode; use independent held-out source trajectories. No language/generalization or G3 claim.

## Artifacts
- `cam_phase27_dht_chronology_2026-12-28.json.gz`: lossless event/graph receipts.
- `cam_phase27_parent_dht_chronology_2026-12-28.json.gz`: exact parent default.
- `cam_phase27_dht_chronology_audit_2026-12-28.json`: independent proof and rank audit.
- Runtime source SHA256 `22f797f0ce993b00a1accd5112741b10df21dcc0511cad7d28cc327b282b2867`.
- Reproduce `python -m tools.probes.cam_native_phase27 --out /tmp/phase27.json`. Parent script `tools/probes/cam_native_phase27_parent.py` in exact Phase XXVI checkout; audit `python -m tools.probes.cam_phase27_audit --current /tmp/phase27.json --parent /tmp/phase27parent.json --out /tmp/phase27-audit.json` (decompress archived inputs).
- CPU contract suite + CAM **3253 passed, 8 skipped, 15 subtests passed** (281.81 s); NightLab/native generation seam **1007 passed** (76.63 s), overlapping groups.
- Compressed SHA256: current `ee927a243d335affce620832cf6cb702469f676d702f265c19fe52a7abf11143`; parent `42a52d054fc01400190c83926d7415473b5169aff33d1e2f23f3a0d2dd415541`; audit `89e177a70d6b470df733e9b5736d49b4ad8e21028510ffbb0dc46f46792cdd70`.
