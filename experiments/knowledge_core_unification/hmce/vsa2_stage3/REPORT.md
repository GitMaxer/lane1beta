# Stage 3 CPU qualification — 2026-12-30

Source: issue #114 SYNARCH architectural correction. Seeds 8311/8317, real working widths 256/512. This report separates controlled algebra, HKB interoperability, and native input transfer. Stage 3 admission to physical readout: **NO GO**.

## A–D: controlled distributed relation memory

In each seed/width model, two different unknown permutations and context-specific complex phase transforms are planted by the generator. Theta is learned from 24 groups/role; 4 independent new paired groups/context/role populate M. Calibration groups and acquisition groups use disjoint generated source vectors. 24 held two-hop queries per model; no intermediate or target identities, no held answer derivatives in cues. Exact correctness = mean squared complex error < 1e-4.

| Control | Correct final composition (96 held, two seeds × two widths) |
|---|---:|
| Distributed binding, learned role operators | 96/96 |
| Direct phase table with identical learned operators and source pairs | 96/96 |
| Independent coordinate marginal phase, no correspondence | 0/96 |
| Ordinary nearest source vector, then its observed target | 0/96 |
| Correct operators, reversed order | 0/96 |
| Inverse after first hop | 96/96 |

The model is deliberately matched to the planted operator family: neither natural semantic depth nor an exponential capacity gain is demonstrated. Direct learned phase table is an exact equal-information/equal-slot comparator. Only the operator's structured composition is qualified. Direct table and weights-only refitting also change predictions correctly; only M demonstrates the change while Theta remains frozen. Model precision is defined only for the stated synthetic task.

All four fixed-query counterfactuals passed: B evidence conflicts with A => no inferred output; revoke A => actual new endpoint vector (old vs new MSE 4.0); wrong/unknown context, self/sham writes and exact duplicate receipt denied; protected relation and unrelated context unchanged; exact witness and novel inference separate; read-only seeded A stays unchanged. Two additional A→B cycles per model (8/8) acquired the appropriate endpoint with independent new groups while retaining protected knowledge. Theta pins remain identical. 4/4 exact packed reopen, same M digest/read, sparse indexes rebuilt. Exact source authority is not authenticated by these synthetic group strings.

Contamination stress (20 source groups, independently perturbed valid phases with angular noise sd .15, wrong pairs with random endpoints; 24 held per seed/width): at 0% and 5% corruption, 96/96 accepted/correct **each** (MSE < .10); at 15%, 30%, and 100% corruption, 0/96 accepted **each**, 0 false confident; precision undefined for zero acceptance. A minority of systematic contradictory groups may be masked by the coherence threshold; actual Atlas conflicts retain separate explicit status.

Cost, per model (exact serialized M bytes incl. complete witness journal and metadata; not resident NumPy/Python overhead):

| Real width | phase bundle | frozen Theta numeric + inventory estimate | initial M | M after changed relation | M after cycles |
|---|---:|---:|---:|---:|---:|
|256|6144|1241|41844|50616|85672|
|512|12288|2265|80756|97720|165544|

Phase table with the same registered slots uses the same payload as bundle and needs no orthogonal keys. Operator-only two-hop latency measured over 120 repetitions/model: approximately 69–93 μs distributed vs 20–27 μs cached direct table on this CPU. Metadata and historical retention dominate; no storage or runtime superiority. Exact in-memory sparse indexes reconstructed from journal; index resident bytes not included. Time measurements are not speed guarantees.

## Actual pinned Stream B interoperability

HKB f414096368ff93aa71edc0c7a39331e8c6f69b7d exact package files materialized from Git objects, in a temporary directory. 47/43 known microzones at seeds 8311/8317 respectively. Stage1 contrast/reliability → HKB barycentric/level vector bitwise equals the actual pinned `Field.vector()`; reverse triangle error max 2.83e-8, levels/masks exact. Reliability separate sidecar. Actual HKB Atlas-backed read: observed identity david with two groups, conflicting identity denied, conflict revoke restores david, all evidence revoked => unknown. Held HKB spatial query has zero factual mask and a goal inferred bit, with 32 inference receipts kept separate. Both seeds pass. No execution authorization, no runtime reader activation, no merge of other track.

## Native Flat input, CPU and real GPT2 BPE

Exact source package SHA-256 bfe9bdeeaf6550ec7f442672585f58b27d791568a4a3f0ba17ae3dcceeb84673 (238 Python files); CPU Torch 2.5.1+cpu. Actual BPE vocab and merges verified to original asset hashes. 1056 distinct authored input strings per seed, 64 axes in all partitions (512 fit rows, 256 reviewed +16 unsurveyed calibration, 256 reviewed +16 unsurveyed held; 2 fit phrase groups/axis, 1 cal group, 1 held group). 15,320 native token observations and 67,584 temporal codec events per seed for typing corpus; actual cortex global clock and chemistry clock 0→0. No physical training, no native generation. Shared phrase templates are controlled scope supervision, not broad independent natural language; unknown ordinal levels remain unknown. No semantically unqualified M write.

| Arm | raw joint correct /512 | raw scope correct /512 | top-5 joint /512 | admitted correct /512 | unsurveyed admitted /32 |
|---|---:|---:|---:|---:|---:|
| stock64 |13|467|33|0|0|
| repeated stock256 |13|467|33|0|0|
| ordered256 |22|458|76|0|0|
| scrambled token order256 |7|337|33|0|0|

Stock and repeat exact aggregate control; ordered improves raw joint vs stock but worsens raw scope compared to stock. Predeclared calibration gate >=90% exact joint precision, >=8 calibration admissions; no arm meets it for either seed. Zero admissions = precision undefined, not "100% safe" or learned typing. 64-axis supervision is not 64-axis acquisition. Rank of derived features is not independent source information.

Separate role-reversal probe on native input vectors: 20 calibration pairs, 8 M acquisition pairs, 12 held names per seed/width (48 held in total), shared syntax, source-disjoint names. Real sensor features mapped to complex phases; random projection width does not create information. 0/48 admitted due incoherent residuals, raw errors do not consistently beat identity or shuffled-pair control. Mean coherence ~.684–.758, below .90. Actual native role transformations unqualified. No target identity is in input to the learned role operation.

Raw receipts: 2,224 JSONL rows (2 seeds × 4 modes × 272 held, plus 2 seeds × 2 widths × 12 role probes), SHA-256 uncompressed cd958ae88456094e7d989b2400e5db5fb6a9de842ac7d8bd054b2ea0d4f96f21. Privately archived; aggregate JSON here.

## Regression and gate

46/46 Stage3 + Stage2 + Stage1 + shared microfield tests; 55/55 existing Wave3–6 tests (one third-party pytest deprecation warning); 101/101 total. Exact HKB interop and four independent seed/width experiment receipts separate. Stage 2 runtime files unchanged. No promotion of hooks or main.

**Next stage recommended: source-grounded typed acquisition and noncommutative operator learning beyond a planted phase family.** Coordinate with ZANO and HKB: enlarge independently reviewed paraphrase and competing scope/role groups, evaluate factorized family/axis heads retaining whole interpretations vs learned contextual subword/temporal features; use masked grounding and calibrated abstention. Compare low-rank/shared residual binding to equal-budget flat phase operators with measured metadata and bounded retention; use real matched paired observations with changed relational context, not merely random vector transforms. Validate actual joint read frame and frozen-parameter M-only counterfactual on a connected, source-qualified A/B state. Then (and only then) test D1–D7, phase-qualified event grants, matched gain/sham and native full-vocabulary response/retention. The prior Wave5 intervention does not bypass this gate.
