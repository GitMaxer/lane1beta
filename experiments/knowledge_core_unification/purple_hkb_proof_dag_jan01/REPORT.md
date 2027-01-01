# Purple HKB compositional source-qualification: shared scoped proof DAG (2027-01-01)

## Design and scope

Recurrent traversal here means iterative **exact** edge retrieval, where the qualified endpoint of step i becomes the subject of step i+1. It is not a new VSA resonator, a trained trajectory, or physical neural activity. The earlier P192 and Jan1 resonator tests failed against exact baselines. This work evaluates a complementary sparse source-conditioned path certificate: jointly prove every hop using current actual HKB Atlas, retain ambiguity instead of averaging, and share identical typed subqueries/proofs within a batch. No memorized route table, hidden target, pretrained path, trained weights or source write is involved. No new inferred path is inserted into knowledge M; geometry/physical readout is not claimed.

Current HKB `KnowledgeBody.read` is exact source authority for direct edges. `KnowledgeBody.follow` accepts caller-provided hop packets and stops on non-observed, enforcing same scope and time order; it does not enumerate unknown intermediate identities or preserve competing paths. The optional [HKB TimedPaths](../hkb/path.py) is a two-ended known endpoint middle-candidate search using P92 positive incidences and current exact reads, not unknown intermediate multi-hop retrieval. Our module takes only an initial identity and ordered typed steps (one to three) and recursively grounds intermediates, tracks all live corroborated alternatives separately, and exports a shared immutable proof DAG.

The primary `lazy` strategy dispatches the existing HKB indexed read for each unique (scope,context,time,predicate,from-role,source-id,to-role), sharing only current in-batch probes. The `source_index` strategy uses exactly the body's current trusted posting keys to find candidate event IDs, then checks live Atlas event variants, all receipt pins, declared independent source group minimum and exact role/value. It bypasses unused microfield and interval calculation for this **graph-only** packet; this is not an optimized replacement for the full factual HKB read. A direct unshared baseline calls the full existing HKB read per path step and returns the same DAG serialization. A strong exact flat graph control reconstructs all live incidence lists once by independent traversal of actual source journal records; it uses the same direct Atlas proof routine and same in-batch sharing. It is not an intentionally weak repeated full scan. A proof-blind graph search would be cheaper but has unequal authority, so not used as principal baseline.

Rules:
- Exact location (scope and context) across a chain; nondecreasing explicit time; no implicit jump between different episodes or context labels even if source identity is identical. A future explicit context-transport mechanism must prove an actual cross-context source relation, not assumed here.
- Every step has explicit predicate and ordered role pair. Actual source roles validate; unknown schema/identity, missing edge, weak evidence or explicit absence refuse.
- Conflicting current Atlas event blocks even if another positive edge exists. Ambiguous HKB query exposes separately corroborated positive event alternatives as proposals only. If any alternate fails a later hop, it is retained as a failure, never used to disambiguate by omission. Convergent paths with same target but different occurrences remain distinct.
- Current exact owner object and Atlas epoch before/after query. Session bound to owner and epoch; revision/retraction invalidates all old certificates. In-batch cache only; no cross-epoch cache; identical subquery computed once.
- Bounded requests, probes, per-route paths, and distinct proof edges; exhaustion returns no partial DAG.
- Versioned wire `hkb.proof_dag.v1`: request hash, owner namespace/epoch, path outcomes, incomplete reasons, typed probe IDs and edge DAG, exact source receipt pins, identity/role/provenance, `source_authority=false`, `execution_permitted=false`. A `composed_candidate` is a conclusion over witnessed edges, never an externally observed fact. Current re-query verification checks complete semantic object. Ordinary immutable Python sources are trusted; no claim of arbitrary direct memory mutation security, cryptographic source-group authentication, or concurrent atomic operation.

## Benchmark: actual current HKB source journal, no stored path

Measured HKB checkout shared merge `780ba8d40ecbd8cc87ebb6a2f614712b097b3a7a`. Three fresh synthetic authored source cohorts, seed7403/7411/7417, root count24/64/128, hubs4/4/8. All individual relation observations entered actual `KnowledgeBody.write` with two source groups (or explicit deliberately insufficient/conflicting controls). No path labels or terminal IDs supplied to retrieval. Independent generator's held answer is a composition of source permutations, not a path record. A two-hop prefix and three-hop full path share source and are correlated, not separate independent worlds.
- **456/456** request groups complete exact full semantics, proof pins, per-edge IDs, ordered complete paths, failure records and selections across all 4 strategies. 216/216 held complete three-hop and 216/216 two-hop endpoints correct or independently expected intermediate. 24/24 control requests correctly refuse (including ambiguous complete and partial alternatives, weak/negative/conflict/unknown/ungrounded, explicit cross-context refusal).
- Actual removal of one witness on shared downstream edge blocks all **38/38** affected old paths, preserves all **178/178** unrelated source paths across the three cohorts. Old session refuses stale. Separate unit test changes a source occurrence in another context with same scope/event ID, produces actual across-context Atlas conflict, then valid staggered source revisions restore only corrected routes.
- 8/8 focused tests, including no unique result for convergent alternate proof paths, exact reverse fan-in ambiguity, foreign same-shaped owner, no partial budget result, and stale prior revalidation. Both forward and inverse branches are ordered; no implicit role swap.

CPU timing: medians of four rotated method-order repetitions (same fixture/current owner), separate Python tracemalloc query-only measurement. No native code/physical ticks. Flat adjacency build charged every batch; HKB prior existing posting cost part of its established source write lifecycle, not charged per query. Full-wire bytes measured after query, not timed as part of retrieval. All implementations share the same final DAG, so timing compares retrieval, no output-size confound.

| Roots | Batch requests | Probe demand | Unique exact probes | uncached full HKB ms | lazy HKB ms | flat eager exact ms | direct source_index ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
|24|56|134|40|20.747|7.274|4.866|4.354|
|64|136|334|80|49.538|14.477|10.323|9.109|
|128|264|654|152|97.278|25.801|20.791|19.201|

272 actual unique probes vs 1,122 requested: reduction 75.8%. Direct source-index strategy 4.77×/5.44×/5.07× vs uncached full HKB; modest 10.5%/11.8%/7.6% median time reduction vs strong eager graph join. **The shared full HKB read strategy is slower than strong flat graph join** because it computes fields not needed for this proof. Direct source_index improvement comes from existing live sparse postings and proof DAG scheduling, not better representational geometry; if an independent flat graph already had an equivalent qualified persistent incidence index and batched probe cache, advantage may disappear. Extra feature fields/readout would require ordinary HKB read. Do not claim a universal graph, HKB or neural speedup.

Wire comparison: full expanded self-contained branch-proof encoding duplicates all visited probe/edge proofs per complete branch or failure. Verification explicitly reconstructs union of probe IDs and edge IDs from expanded records. Both carry same candidate, failure and provenance information. The compact wire stores proofs once and refers by IDs.
| Roots | Compact DAG bytes | Equivalent full expanded branch bytes | Compact reduction | Simpler expanded positive edge payload bytes (excludes full failure proof) |
|---:|---:|---:|---:|---:|
|24|49,804|171,124|70.9%|75,797|
|64|108,684|417,524|74.0%|191,517|
|128|209,977|812,269|74.1%|376,949|

Python-traced peak query allocation bytes (same previously initialized source owner; not full process RSS, no unmatched persistent memory claim):
|Roots|Uncached full HKB|Flat eager|Direct source index|
|---:|---:|---:|---:|
|24|237,964|157,540|125,496|
|64|506,572|297,871|241,258|
|128|947,239|548,621|441,259|

## Actual UKC01 exact observed_path and sparse index control

Isolated sparse checkout of current multidimensional `1f7c2c91686a3701b5ee939dba569efe0181380a`, fetched no changes to upstream. SHA256: core/knowledge_core.py `c96a45a15f265ae4cc5ee1e676390fcc96760e818d629e1983e7529c0802b8d2`; next_index/indexed_core.py `c4d767f0e1eebe348335df147865e40c885ee46587f8f3d16ca2ad2570320971`. Reproduces original pinned sources of next_role index composition.

Project the same authored source occurrences into separate UKC WitnessFabric through actual Evidence API: concatenate scope/context/time/predicate into explicit synthetic scope; same opaque endpoint names, original witness/source and group IDs, independent 64D anchors. First query is separately registered as actual synthetic external cue through `observe_cue` with two groups. No intermediate cue receipt invented, actual observed_path derives each intermediate from source proof. Geometry vectors of UKC are not HKB feature fields, so no equivalence of complete proof/geometry across frameworks. UKC `observed_path` may output an observed_path proof with native direction; our HKB output is a composed candidate only. UKC exact ordinary and index outputs match full Answer dataclasses; compare HKB with UKC only endpoint or abstention, not stronger authority.

- **450/450** current UKC ordinary vs indexed complete Answer equality. These are 432 two/three-hop positives with all final identities equal to HKB composed candidate; 18 nonpositive controls both refuse a unique identity.
- Status vocabulary: HKB weak-only insufficient_evidence vs UKC unknown, HKB explicit_absence vs UKC observed_negative; both correctly refuse; ambiguity/conflict/unknown common. HKB-specific ungrounded and cross-context restriction not forced onto UKC (UKC explicitly permits scope-changing hops, with one first cue and derived current row proof). Don't equate these contracts.
- Source revoke on same projected shared downstream witness: **216/216** full UKC exact/index Answer parity and HKB endpoint/abstention parity; 38 affected blocked,178 preserve. HKB stale session check is a distinct proof contract. UKC current index and existing exact path recompute after retraction.
- Median per UKC observed_path exact/index ms after index preflight by cohort: 0.277/0.334, 0.500/0.488, 0.897/0.764. These full single requests include direction and approximate candidates; HKB batched DAG returns fewer kinds of information, so not fair to claim a performance advantage over UKC. Benchmark records direct measurements and matching identity and refusal, no authority or transport equivalence.

## Reproduction / admission

In this experiment directory with repository root in PYTHONPATH:
```bash
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest -q
python benchmark.py > results.json
```

For UKC actual exact control, materialize pinned checkout files under any path D. Add these D-relative imports before HKB repo root:
```bash
export PYTHONPATH="$D/experiments/knowledge_core_unification/core:$D/experiments/knowledge_core_unification/next_index:$D/experiments/knowledge_core_unification/vendored_frontier:$D/experiments/relational_fiber:$D/experiments/multidimensional_knowledge/fabric/integrated:$D/experiments/multidimensional_knowledge/fabric:$D:$HKB_ROOT"
python ukc_control.py > ukc_results.json
```

8/8 focused tests pass. No runtime, initial source parser learning, M 256D/512D vector factorization, native free EOS, semantic inference, physical evidence, or biological claim. Use as opt-in read-only proof DAG for source-conditioned query bundles, not automatic HKB/UKC runtime admission. Compare actual content geometry and learned operators separately; source graph traversal only certifies observed edge links, never converts hypotheses to facts.
