# CAM LXIV: acquisition-causal relation volatility prior versus actual observed evidence
**Default-off. Exact causal metadata and observed-source integrity; aggressive adaptive graph prior failed, source-first method recovers evidence without an adaptive-ranking benefit in this fixture.**

Separate factual eligibility from relevance. A caller-declared relation's correction observations are actual acquired terminal-store version records with explicit within-key supersession links. At query knowledge cutoff K, count one event N per correction acquisition (not each parent link); sum observed exposure duration T=Σ(K−first acquired time per known key), including the currently right-censored period. With Gamma prior alpha=.5, beta=50 ticks, posterior mean acquisition correction rate h=(alpha+N)/(beta+T). Use optional rank weight exp(−h×age) on already eligible actual native PPR candidates. Controls: no age weighting; fixed half-life128 ticks; bounded soft prior weight .75+.25 exp(−h×age); anchored hazard retaining the strongest actual native candidate before spending remaining budget. No inference of truth or recency override: existing exact bitemporal validity, conflict/unknown, residency, owner address and source provenance admission precede weighting. Actual native recall scores never overwritten, only budgeted address selection. This is a declared-acquisition correction-rate heuristic, not a probability an assertion is true.

After development fixture's graph prior suppressed native observed evidence, test three consumer-first variants (unaltered native rank, hazard, hazard-soft) with the full exact metadata-eligible allowlist, rank only the sources already in the same actual native recall receipt, then preserve selected actual scores/order. Consumer-only scope rejects direct/PPR operations. No fabricate new source or context; future records not used in hazard statistics. Current graph under exact metadata acquisition filtering is not a reconstruction of historical graph topology.

## Actual data and results

Seed435 is a development fixture used to identify the failure and choose bounded controls/consumer-first correction; seeds437/441 are **fresh independent reserve** fixtures after final mechanism fixed. 51 native terminal stores, 348 actual training ticks, 18 explicit supersession observations, matched 72 real Life read ticks and 360 scenario/consumer comparisons per arm. 540 graph plans per graph arm, 640 selected IDs summed. All independent audits reconstruct prefix-only (already acquired) exposure/rates and exact native candidate weighting, no unknown/conflict admitted, 3 actual stale/eviction controls reject. At final cutoff stable observed h=.001984/tick (0 corrections,202 exposure), volatile h=.031863/tick (6 corrections,154 exposure), same true fixture declaration pattern across seeds. Rate is grounded in recorded correction events, not inferred factual confidence.

| Graph-first ranking | Changed plans /540 | Mean selected source age (ticks) | Positive groups /360 | Actual vote mass | No admitted context |
|---|---:|---:|---:|---:|---:|
|Native graph|0|65.67|66|24.9027|294|
|Fixed decay|210|35.91|143|36.5120|162|
|Relation hazard|168|71.62|0|0|228|
|Hazard soft|100|68.93|0|0|360|
|Hazard anchor|152|68.68|0|0|228|

The adaptive prior favors stable old records at the expense of currently useful raw source evidence; soft weighting and anchoring top graph candidate do not recover it. The fixed recency control improves native graph evidence in the fresh reserves, but that is not semantic or answer accuracy.

| Actual consumer-first variants | Positive /360 | Actual vote mass | Actual retained sources | No admitted context |
|---|---:|---:|---:|---:|
|Observed native rank|165|36.6526|440|96|
|Observed relation hazard|165|36.6526|440|96|
|Observed hazard soft|165|36.6526|440|96|

All consumer-first variants have 440 eligible observed candidate IDs, **zero** actual cases exceed budget4, and zero resulting rank-selection changes. Thus the improvement comes from selecting real observed eligible sources, not from adaptive hazard weights. Graph native→observed native gives +99 actual positive groups, 66→440 retained source occurrences and fewer empty contexts. In development seed435, observed variants preserve the native66 positive groups; in fresh reserve437/441 graph native gives0/240, fixed77/240, observed all99/240, while every adaptive graph prior remains0/240. This is a valuable failure of graph-first temporal ranking under this geometry; preserve user knowledge integrity instead of promoting an unhelpful heuristic. Future wider observed source lists/budgets could test prior ranking when it can actually change the selected set; no unsupported efficacy claim here. Source integrity only; no generated answer accuracy or G3 claim.

Source SHA 37616c134a54f259997c0e83a075e05dc7096a0df31d9ad9a554936dd2cbf90c; [raw gzip JSON](cam_phase64_native_relation_prior_2026-12-28.json.gz) SHA 8a099d6690c54a656e8c25f7bba4ac2481c48970a1d9f9024a821ac27b71feb5; [independent audit](cam_phase64_native_relation_prior_audit_2026-12-28.json) SHA a02f31c18ed365393838ccf20473bcd98297813aa651eef9e752cfe5a422b447. Unit3 passed.

## Research and prior evidence
- [Temporal validity in retrieval memory (2026)](https://arxiv.org/abs/2606.26511), [MemConflict (2026)](https://arxiv.org/abs/2605.20926), [Time-dependent Personalized PageRank](https://pubmed.ncbi.nlm.nih.gov/39213013/), [CompassRAG source-linked retrieval](https://arxiv.org/abs/2612.14996). These motivate temporal metadata and evidence applicability, not the numerical hazard heuristic or its effectiveness.
- [LXIII actual observed-source closure](CAM_PHASE63_NATIVE_OBSERVED_PREFIX_2026-12-28.md): consumer-first planning remains the useful mechanism; the adaptive prior is not release-ready.

G3_tested=false; release_permitted=false.

Local CPU contract: 3388 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
