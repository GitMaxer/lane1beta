# CAM Phase XXV — Bitemporal native DHT candidate selection

**Research only.** Parent XXIV f887093962c2cdf7574969081b3e9fc1ef3a7fec. No default behavior, checkpoint schema, language logits, graph PPR or production speech policy changed. This implements the missing connection between the Phase I bitemporal reference ledger, Phase XXI actual episode-address provenance, and direct native multiprobe retrieval.

## Research and mechanism
- [Zep temporal knowledge graph](https://arxiv.org/abs/2501.13956) (preprint): distinguish changing facts from historical evidence.
- [Graph-native bitemporal memory store](https://arxiv.org/abs/2607.26520) (2026 preprint): immutable identity and independent valid/transaction time; reported temporal retrieval post-filter dilution motivates this exact native comparison.
- [ConTExT](https://aclanthology.org/2026.findings-emnlp.706/) (EMNLP Findings 2026): temporal constraints during subgraph exploration instead of post-hoc conflicting paths.
- [STRATA](https://www.microsoft.com/en-us/research/publication/strata-spatiotemporal-alignment-of-agentic-memory-for-long-horizon-preference-tracking/) (NeurIPS 2026 workshop): infer evolving attributes from past state evidence rather than treating all relevance as truth.
- [HippoRAG 2](https://proceedings.mlr.press/v267/gutierrez25a.html) (ICML 2025): associative retrieval via native graph analogues; no external LLM or text extraction here.
- [LongMemEval](https://arxiv.org/abs/2410.10813): independent abilities include knowledge updates, temporal reasoning and abstention. This tiny controlled receipt benchmark is **not** a LongMemEval score.

A stable logical fact identity is the hash of declared recipient namespace plus entity/relation/context; it does not depend on the mutable native address vector. Each version binds a different actual native integer DHT episode ID and attested slot/bound role-code address hash, exact physical terminal acquisition tick, payload digest and observed chronology. Content is caller-declared synthetic TRAIN material; metadata never claims independently extracted truth.

For key (K), valid world time (v), observation/acquisition time (t):
```
eligible evidence E(K,v,t) = {r: key(r)=K, acquired(r)<=t, valid_from(r)<=v<valid_until(r)}
remove transitive superseded records only when correcting record applies at v,t
if independent active values disagree or explicit unknown conflicts: abstain
if known but no exact live uniquely owned attested DHT version: unavailable
DHT prefilter = native candidate scores restricted to exact eligible IDs, then native top-k
```
Open validity interval is allowed. No record can shadow a predecessor before acquisition or outside correction validity. Unknown is not empty string or a stale default. The native LSH buckets, probe count, role basis, live canonical receipt checks, salience weights, tie ordering and actual similarity function remain intact. Filter only in explicit `dht_version_trial` scope on exact bound owner. Native still inspects the same bucket records; no claim of faster lookup or memory savings. Value text is never injected into native candidate scoring or returned by the hook. An eligible ID still must occur from actual native LSH candidate search; otherwise it is a genuine miss. Scope and binding are data-only research sidecar, no durable checkpoint migration.

## Experimental controls
Three seeds; eight actual distinct native language TRAIN stores per seed (two interleaved explicit version trajectories; 48 training physical ticks per seed). 24 real terminal writes and 24 attested unique version addresses, six owner-specific stable fact identities. Old and later content from the same semantic key binds different native episodes; acquisition from actual terminal clock (6,12,...48), world valid times externally declared (0,10,12,14). One caller-declared unknown is represented by explicitly identified synthetic training payload, not a guessed semantic negation. Native query cues fixed to earliest/latest actually observed stored query address **regardless of as-of truth**; no target-correct cue selection. Retrospective filter against full current resident bank, not simulation of historical neural state. Query grid (2 fact keys × 2 source cues × 5 world times × 9 acquisition cutoffs × 2 top-k budgets × 3 seeds): 1080 deterministic comparisons, 120 distinct seed/key/cue/status/support/top-k states, repeated cutoffs not independent observations. Native unfiltered, native top-k then postfilter, native prefilter (same LSH probe count and inspected-record count). Auxiliary native top-8 receipt independently proves scoped candidates exactly the eligible tail of all naturally retrieved candidate scores and actual shard counts. No candidate added by the sidecar.

| Status / top-k | Count | Native top-1 correct eligible ID | Post-filter at k hit | Pre-filter at k hit |
|---|---:|---:|---:|---:|
| Known / 1 | 348 | 105 | 105 | 286 |
| Known / 3 | 348 | 105 | 212 | 286 |
| Unknown / 1+3 | 204 | — | 0 | 0 |
| Independent conflict / 1+3 | 180 | — | 0 | 0 |

Across 696 known comparisons, prefilter **572/696 (82.18%)**, postfilter 317/696 (45.55%); 124 misses reflect no eligible address in native LSH candidate pool, not compensated by external lookup. On all 384 unknown/conflict comparisons, unfiltered retrieval returned at least one candidate, strict scope returns none. Raw native candidate list contains at least one as-of ineligible record on 975/1080 queries; filtered candidate violations **0/1080**. This measures actual candidate eligibility, not harmful factual answers or language accuracy. All 1080 comparisons share identical native inspected-record/probe budget, and actual score and shard-count receipts equal the eligible portion of native complete-candidate ranking. Three isolated explicit actual DHT eviction cases remove historical address: ledger history remains, status becomes known_not_resident, and genuine native scoped retrieval returns no candidate; no reconstructed address. Exact full runtime restored to initial fixture in every seed. No claim of unseen cue generalization, concept/episode PPR temporal paths, retained language recalls or G3. Those are follow-up integration targets.

## Artifacts
- `cam_phase25_dht_version_2026-12-28.json`: raw, SHA256 `885b30c325c509b37c84784720f98045600fbe2ac2455e9dadfb10f01838039f`.
- `cam_phase25_dht_version_audit_2026-12-28.json`: independent ledger and native score audit, SHA256 `39f4bad97ed15aa8286dbba0023030d4472c651366a2a348177c8aaed4b2548d`.
- Runtime source `425eb82a828499769412f6990cae32c725783e73df6bb9785c658053b5b22a9b`.
- `python -m tools.probes.cam_native_phase25 --out /tmp/phase25.json`; `python -m tools.probes.cam_phase25_audit --input /tmp/phase25.json --out /tmp/phase25-audit.json`.
- Local CPU contract suite + all CAM **3250 passed, 8 skipped, 15 subtests passed** (254.14 s); NightLab/native generation seam **1007 passed** (77.24 s); overlapping groups.
