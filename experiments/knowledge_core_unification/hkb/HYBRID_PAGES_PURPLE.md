# PURPLE · Adaptive hybrid page (detached, 2027-01-01)

Base: `multidimensional` 1f7c2c91686a3701b5ee939dba569efe0181380a. HKB-04 `superposition.py`, HKB `affine_capacity.py`, `adaptive.py`, `sealed_read.py` unchanged. The latter already provide conditioned Walsh pages, reduced simplex affine admission, adaptive derived search and sealed transport; this experiment is not a relabeling of those.

## Mechanism and scope

For each source-qualified ordered HKB address and paired facet, `HybridPage` places the ordinal level in a disjoint systematic coordinate, while distributing its three observed triangle weights across the remaining address-bound Walsh rows. Each retained category column is normalized; the direct block is identity. The decoder solves the 3n relational unknowns only and independently validates the n direct levels, full accepted condition ≤ 32 and absolute residual ≤ 1e-8. Existing HKB simplex and level validation remains. Failed capacity/conditioning splits pages; single dense fields may explicitly use the stock bound codec rather than admit a singular layout. Both codecs are included in the generation digest.

Each domain (scope, context, time, predicate) gets local pages. Revisions and removals rebuild the touched page; unchanged verified page objects retain their bytes. New addresses first try the last same-domain page and otherwise allocate new pages. This is physical page locality, **not** an O(changed) ingestion implementation: `refresh()` still revisits Atlas evidence, checks the generation and reads all postings to determine current content. No global W or Θ mutation.

Directory stores only slot masks, address and proof; signal is field payload. Distinct scopes and roles remain source-qualified. Recovery decodes geometry first, then independently checks current Atlas facts and exact witness pin. The latter is a validation oracle, never decoder input. A rehashed substituted generation is refused until rebuilt from current source witnesses. The adapter exposes levels, relational triplets, evidence pins, generation and uncertainty independently with `execution_permitted=False` and no fabricated confidence. It deliberately does not implement the stock `Memory.pages` protocol, which would let old `ReadPlan` alias incompatible codecs. It is not a new factual authority, an HKB/UKC runtime integration or native cognitive proof.

## Controls and results

Three new seeds 17383, 17389, 17401; 36 correlated typed addresses spread across three contexts, both triangle mixtures and vertices. Synthetic `KnowledgeBody` evidence via two independent declared groups; all methods share one exact source per world. Per width, acquire 36 positive addresses, correction+insertion 37, revocation 36; plus wrong-context/reverse/missing probes. Every method at each width: **327/327 positive, 24/24 negative, 0 wrong, 0 refusal of expected positive**. Across two widths each gives 654 positives, 48 negatives; the widths reuse the same worlds, not independent samples.

Matched `domain_bound` is the strongest mechanism ablation: same page packing, width, budget, update strategy, evidence check and field semantics but ordinary all-distributed Walsh block. HKB stock and current dense affine are additional baseline controls. The flat direct address control stores exact values and the same slot metadata, verifies current source on each read and is faster; its memory budget is less than every HKB configuration. Flat bytes are modelled serialized FP64 payload + directory + epoch, excluding Python object overhead, and do not claim a storage savings against exact packed implementation. The stock HKB baseline recovery differs from candidate in independent factual verification (stock verifies generation but does not check payload against source at each read), so compare the equally guarded `domain_bound` for codec latency.

Medians of 3 actual CPU runs, one BLAS thread; serialized signal+directory+generation/epoch bytes, time in ms; no shared basis or workspace memory charged in this table (the same Walsh basis is used by HKB variants). Flat doesn't need it.

| width | approach | pages | bytes | build ms | update ms | read median ms | same page objects after update |
|---|---|---:|---:|---:|---:|---:|---:|
| 256 | stock | 4 | 13413 | 21.09 | 18.738 | 3.770 | 1 |
| 256 | hybrid75 | 3 | 11429 | 18.30 | 9.862 | 4.087 | 2 |
| 256 | hybrid90 | 3 | 11428 | 17.488 | 14.172 | 4.090 | 2 |
| 256 | domain_bound | 3 | 11425 | 22.885 | 11.785 | 6.203 | 2 |
| 256 | affine_dense | 3 | 11382 | 21.09 | 21.927 | 7.062 | 0 |
| 256 | flat | — | 9704 | 3.571 | 3.523 | 0.099 | — |
| 512 | stock | 2 | 13409 | 42.93 | 42.78 | 16.882 | 0 |
| 512 | hybrid75 | 3 | 17573 | 22.035 | 17.467 | 5.211 | 2 |
| 512 | hybrid90 | 3 | 17572 | 21.886 | 17.312 | 5.218 | 2 |
| 512 | domain_bound | 3 | 17569 | 31.07 | 24.27 | 8.547 | 2 |
| 512 | affine_dense | 2 | 13428 | 40.256 | 42.433 | 32.404 | 0 |
| 512 | flat | — | 9704 | 3.148 | 3.451 | 0.095 | — |

Against `domain_bound`, the equal-page-budget hybrid median reading time decreased 34.1% (256D), 39.0% (512D), with +4 serialized bytes per generation. Worst condition across worlds: 10.606 vs 12.736 at 256D, 3.394 vs 4.129 at 512D. Against stock 256D HKB fewer pages and lower update cost come from domain packing (the ablation shares this), native response is unmeasured; at 512D domain isolation increases bytes by 31.1% vs stock. This is not a globally optimal allocation strategy. Hybrid 90% offered no initial page saving on this panel. Direct systematic levels lack redundancy and erasing a direct level coordinate may lose the observation: HKB erasure solver is not compatible. Keep explicit codec, never stock default. No GPU or native organism tests in this subexperiment; no claim of improvement over flat or semantic acquisition.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest experiments.knowledge_core_unification.hkb.test_distributed experiments.knowledge_core_unification.hkb.test_hybrid_pages -q
python -m experiments.knowledge_core_unification.hkb.hybrid_benchmark
```

20/20 focused tests, including 6 new: stale and exact source scope, deterministic read, rehashed substitution, selective revision/new acquisition/revocation, conflicting witness without averaging, dense fallback and source-channel separation. See `hybrid_results.json` for measured raw records (all timings are experimental medians).
