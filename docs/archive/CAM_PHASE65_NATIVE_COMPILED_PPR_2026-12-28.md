# CAM LXV: exact reusable native episode and concept PPR adjacency
**Experimental default-off. All repeated neighbor normalization eliminated, but current strict digest/setup overhead prevents default acceleration.**

Compile the exact existing per-snapshot native sorted neighbor list and original scalar normalized ratios, for both actual episode graph and concept graph (concept graph remains suppressed under version/metadata eligibility as native). Keep original native PPR propagation order, iteration, pruning thresholds, parent paths, tie-breaking, concept chain and score rounding. Immutable bounded snapshot, exact observed owner/allowed-ID digest, independent scope preflight recompile and stale graph rejection. Use compiled neighbor table only on explicitly admitted snapshot; no approximation, no temporal mixing or mutation, no persistent default cache. An intermediate episode-only cache still repeated concept-stage normalizations, so final version precompiles both.

## Exact native results

Fresh seeds433/439/443 × actual loads8/32/64, 312 real terminal stores, 1,872 real native training ticks. 318 unique native query conditions, 2,862 actual read-only PPR calls (3 repetitions × 3 modes per condition), **all** exact native output equality including rankings, rounded scores, multi-hop chain and concept chain. Independent audit reproduces native ordinary floating point normalization (rescale only on overflow), episode recurrence and concept chain with actual source adjacency. 9 actual native DHT eviction/stale compiled snapshot controls rejected.

| Actual normalization calls across all runs | Plain native | Same-guard observe | Compiled |
|---|---:|---:|---:|
|Episode + concept native normalization|22,365|22,365|0|

However, show real timing tradeoff. Sequential isolated CPU execution, rotate mode order to mitigate ordering bias, three repetitions per condition, median query batches over three actual fixtures. Same-guard observe includes the snapshot preflight/digest guard but still executes native normalization. Plain is the ordinary native method; metadata context already verifies eligible graph digest.

| Load / actual context | Plain query ms | Same-guard observe ms | Compiled query ms | Additional compiled index bytes (accounted) |
|---|---:|---:|---:|---:|
|8 all|3.36|26.47|25.18|11,096|
|32 all|23.51|221.31|207.49|73,080|
|64 all|55.89|483.95|446.84|192,040|
|8 valid metadata|2.84|2.87|2.87|184|
|32 valid metadata|47.91|48.01|47.02|1,552|
|64 valid metadata|203.49|202.88|201.01|5,840|

All-context compiled improves same-digest observe query batches by about 4.9%,6.2%,7.7%, but is still roughly 7.5–8.8× slower than ordinary unversioned plain PPR because it authenticates the large mutable graph digest at each query. The valid-context query batches are nearly identical (−2% to +1% scale), and compiled setup is longer: median plain setup 1.35/5.89/12.80ms vs compiled5.57/23.50/49.83ms at 8/32/64. Initial compiled build includes independent full snapshot digest and takes about2.88/12.40/26.25ms in all context; scope verification recomputes exact adjacency. The reported byte accounting is shallow tuple/ratio allocation (not whole model RSS). No global speed win or automatic promotion. Future meaningful optimization needs a safely immutable or fully attested mutation-generation owner contract rather than weakening verification or treating reduced operation counts as throughput.

Source SHA e717811037388810e468fac66d8eb0b50ee164a0a063422877a8a093b3bc6bfc; [raw gzip JSON](cam_phase65_native_compiled_ppr_2026-12-28.json.gz) SHA 92c0974427cee97f71c87d8999a5a3812a26307d89025665cb1e82f4c7808184; [independent audit](cam_phase65_native_compiled_ppr_audit_2026-12-28.json) SHA 81bfd6e609ce847ebef7e0e8a2e19ef58d7d7c9dc0ae5a40cc9239a5b10a2d46. Unit2 passed. No added physical read ticks are claimed for ordinary read-only PPR calls.

## Research
- [HippoRAG: neurobiologically inspired long-term memory for LLMs](https://arxiv.org/abs/2405.14831), [dynamic PageRank algorithms and lower bounds](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ICALP.2024.90), [CUHK approximate incremental PPR indexing](https://research.cuhk.edu.hk/en/publications/personalized-pagerank-on-evolving-graphs-with-an-incremental-inde-2/). Distinguish exact existing-recurrence adjacency compilation vs approximate dynamic indexing or end-to-end memory efficacy.
- [XLVIII compiled immutable bitemporal metadata index](CAM_PHASE48_NATIVE_COMPILED_VERSION_2026-12-28.md) is a different optimization with actual metadata-only benchmark benefit; this PPR result should not be conflated with that evidence.

G3_tested=false; release_permitted=false.

Local CPU contract: 3390 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
