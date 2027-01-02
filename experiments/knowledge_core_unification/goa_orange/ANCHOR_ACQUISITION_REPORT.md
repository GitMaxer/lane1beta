# CSA24 — budgeted source-only cross-space anchor acquisition

**Candidate research primitive, not a serving default.** Choose which *supplied common entity* target observations to acquire by the source chart alone. No guessed identity, nearest semantic match, target leakage, HKB write, graph search or native activation. Distinct from CSA03 facet witness selection (which selects a target facet of an already mapped query): this selects acquisition anchors before map fitting.

## Geometry and contract

Let caller-supplied observed source coordinates be normalized by source-only group-weighted moments, with affine intercept `z=[1,x]`. At budget step `t`, score each available candidate with `zᵀG⁻¹z`, `G=λI+Σ z_i z_iᵀ`, λ=.1 fixed. Maximizing this score maximizes the one-step determinant increase `log(1+zᵀG⁻¹z)`. Sherman–Morrison updates the inverse; no target data enters. Group quota requires selecting from the currently least sampled available witness group. A repeated observation cannot create a new source group. Comparators use identical quota and target budget: standardized farthest-first, uniform random (five seeded draws on WISDM, three HKB), fixed caller inventory prefix, full target read. Report actual affine observed rank, regularized condition and logdet; maximizing information volume is not equivalent to minimizing condition, factual authority, or target prediction risk. Independent target group overlap not known during planning; existing strict `align_ranked` checks exact FIT/CAL groups after reading. No retry or substitution when selected association fails.

HKB adapter uses actual `KnowledgeBody.read` via `extract` on source observed packets, explicit target packet list (no coordinates), validates canonical direction/context, unique exact packet/anchor associations, conservative coalescing of source observed witness group dependencies and caller grouping, then only selected target queries + separate CAL queries. Target associations checked by both exact anchor and identity. Existing strict rank-limited numerical alignment + fresh support qualification; orthogonal target complement remains unknown. A target lease never comes from plan digest. Stale/unknown/contradictory target reads fail closed. No caching of source facts.

## Real WISDM independent actor/context transfer

Pinned data and split lineage same CSA21; 12 split×direction cases, 10 FIT / five CAL / 16 HELD actors, 12 known / six new activity contexts. Coarsely paired same participant/activity phone/watch recordings, NOT exact synchrony, causal evidence or independent truth. Preparation splits pinned prior NPZ into source-only NPZ and fixed-row-width separate target bins. Verify prior hashes in preparation; before target file opening, commit selected source row identities for every arm. Target read exactly selected rows, physical seek/read; contiguous full-file comparator one read. Same group-disjoint FIT ridge λ selection (training-fold normalization of both source/target, then refit only selected FIT rows). Commit selected target bytes and CAL/HELD predictions before CAL/HELD target files open; audit hashes separately after prediction. Independent CAL scale common across arms; CAL gain ≥5% vs selected FIT target mean, worst-group MSE coverage diagnostic. One CAL pass, no held tuning, no factual authority. 600 arm/context result rows; repeated splits and multiple random draws are not iid samples.

Mean held RMS across split cases, displayed with known / held-new activity. Random is mean of five draws per case, not best held draw. Full model uses all ~118 FIT target rows; same strong fitting process.

|Device/source|Target budget|D-opt|Farthest|Uniform balanced|Prefix|Full (same split)|
|---|---:|---:|---:|---:|---:|---:|
|phone|10|.950 / 1.072|.959 / 1.128|1.115 / 1.217|1.514 / 1.401|.882 / .994|
|phone|20|.938 / 1.025|.933 / 1.016|.968 / 1.093|1.246 / 1.282|same|
|phone|40|.913 / .987|.934 / 1.015|.912 / 1.027|.977 / 1.093|same|
|watch|10|.872 / 1.033|.989 / 1.160|1.098 / 1.270|1.941 / 1.881|.736 / .920|
|watch|20|.825 / 1.006|.857 / 1.011|.929 / 1.112|1.396 / 1.468|same|
|watch|40|.789 / .997|.806 / .972|.824 / 1.008|.982 / 1.116|same|

At smallest budget, D-opt held-new RMS improves vs balanced random by 11.9% phone and 18.7% watch, vs farthest 5.0% / 10.9%. 5/6 CAL qualified in both directions vs random 15/30 phone and 11/30 watch; farthest also 5/6 both; full 5/6 phone and 6/6 watch. At 20/40, farthest and direct full remain strong; D-opt is not universal. At budget10 affine rank10 <13, regularization needed; D-opt actual average logdet9.97 phone /10.79 watch vs farthest8.02/8.29, random−.85/.21. Regularized condition often worse than random; not a condition certificate. The observed target RMS diagnostic is not native learned semantic or causal improvement.

10 FIT target reads ×96 bytes =960 B vs full mean11,280 B (−91.5% FIT target volume), plus common independent CAL mean8,464 B, so acquisition+CAL target volume reduction ~52.3%; candidate source scan mean11,280 B and all source FIT/CAL/HELD arrays/file setup accounted separately. Sparse seek/read calls10 vs contiguous full call1, so bytes not latency. FIT model setup comparable at smallest budget; planner D-opt adds ~2–3ms vs ~1ms farthest, full planner unnecessary. Full contiguous read typically cheaper in wall time than sparse row reads on local cache. If all observations already accessible in one cheap packet, do not claim speedup. Full archive integrity checks are explicit offline audit volume, not hidden within per-strategy byte metrics. No smaller total map parameters (all direct ridge same dimension).

## Actual HKB controlled typed read fixture

6 seeds × source/target widths4/8 =12 owner fixtures, 156 arms (same target budget, group quotas; target values generated by a noisy orthogonal chart transform). Exact caller inventory generated by one actual source-only 48-row snapshot; each acquisition re-reads those 48 current source rows, no target before selection. 30 candidate anchors, 10 independent FIT groups, six independent CAL anchors and twelve separate held target anchors. Strict rank2 overlap returns only measured candidate projection, not full target point. Actual exact target costs 10+6 vs 30+6 query rows. Unknown complement 2/6 dimensions. At width4, all arms qualify and all accepted held projections within .045; width8 budget10: D-opt 6/6 qualified, farthest 4/6, prefix6/6, random16/18; qualified held 72/72,48/48,72/72,192/192 respectively. D-opt at budget20 width8 falls to5/6, full6/6. Combined D-opt budget10 12/12 CAL and 144/144 accepted held overlap checks, but prefix also equals; no unique advantage in this synthetic domain. No HKB mutation during each benchmark arm; initial actual observation fixture explicitly authored.

Costs: 48 setup source calls +48 current source calls per arm; width4 source receipt bytes ~67KB each, width8 ~78KB; selected target+CAL ~22.4/25.9KB vs full ~50.2/58.1KB; strict projection requalification44 calls at budget10,84 full (plus audit12 calls). Direct held target read itself 12 calls, cheapest if available and purpose only a single held batch. No hidden amortization. Model-bearing repeated reads might benefit under real target acquisition constraints but not established here. Actual HKB tests include two exchanged target queries (refuse exact wrong anchor after fixed planned reads), common observed FIT/CAL source group (refuse before any target read), target revocation (same source-only plan, absent target refused without retry and old map not served), zero rank obstruction. Repeated source groups never become independent evidence.

## Reproduction

```
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_anchor_acquisition --prior /path/to/goa-sparse-downstream --shards /path/to/goa-anchor-acquisition
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_hkb_anchor_acquisition
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_anchor_acquisition
```

Pinned archive hashes inherited from CSA21; generated external shards not committed, compressed rows include source-selection/target SHA/prediction commitments, exact acquisition and audit costs. Use only as bounded candidate acquisition when target reads truly costly and source candidate inventory already explicit. No graph search, auto-generated entity matches, unknown-target imputation, facts or native integration.
