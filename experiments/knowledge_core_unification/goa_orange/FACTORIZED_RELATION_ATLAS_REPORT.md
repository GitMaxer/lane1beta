# CSA37 — exact typed relation factorization with shared actor inventories

Research numerical candidate atlas. No HKB write, native runtime, graph expansion, causal relation inference, or factual authority. Source/target endpoint binding identities are retained; cold numeric integrity is not verification of current facts.

## Mechanism

Given explicitly supplied observed target endpoint vectors y_(actor,context) with exact matched source endpoint IDs, pair a,b has shared actor inventory I_ab = I_a ∩ I_b. Its direct mean displacement is

    r_ab = (Σ_(u∈I_ab) y_(u,b) − Σ_(u∈I_ab) y_(u,a)) / |I_ab|.

Store actor equivalence classes by identical observed context availability mask. For class mask m, one sum per admitted context and group membership bitmask; pair query includes precisely the classes containing both contexts, subtracts exact sums and divides total shared count. No graph traversal or unobserved endpoint completion. Exact input binary64 values converted via as_integer_ratio to coordinate-specific dyadic integer scale; exact integer arithmetic and correctly rounded rational mean guarantee parity to strong direct mean-of-differences, including cancellations. Reversal uses explicit canonical pair orientation and exact negation. Insufficient shared actor group returns explicit refusal; unmatched endpoint mean is a different estimand and never presented as paired evidence.

Implementations:
* Strong dense rounded exact pair table (mean, exact shared actor mask, pair key); raw exemplar atlas (on-demand exact pair intersection); static separate endpoint averages (explicit unmatched estimate).
* Factorized mask-class exact integer sums, then fixed-stride per-coordinate signed-width encoding per class (packed).
* Hybrid mask classes choose at FIT encoding either packed aggregate sums or raw observed coordinate exemplars, whichever exact payload smaller. Incomplete singleton classes often raw, repeated masks aggregate; never invent a missing observation or copy an unseen exemplar. This is a storage representation, not a learned target predictor.
* Explicit memory-first selector: readonly picks smallest dense rounded / hybrid / raw exemplar; mutable picks smallest exact dense-sum / hybrid / revisable raw exemplar; stable tie favors dense. Build overhead included; caller may pick packed or dense for latency. No universal default.
* Strong incrementally revisable dense exact-sum baseline (not merely full table rebuild). Value revision requires exact old endpoint binding and supplied new endpoint for same actor/context, frozen normalization; missing availability changes require full relevant actor inventory, intentionally unsupported by value-revision API. Factorized/hybrid touches only one class/context sum or raw slot, dense exact-sum all dependent pairs. If new exact scalar requires finer dyadic scale, rescale affected coordinates of stored sums explicitly; other numerical values remain exact. No hidden old-vector reconstruction.
* Canonical binary numerical capsule: exact actor/context IDs and three digests per observed endpoint (source, target, normalized-coordinate binding), exact group masks, exponents, fixed-width signed sums or raw exemplars, rounded dense mean table. Actual payload byte count equals model encoding; exact expected capsule SHA required for restoration, canonical parse/reencode, raw exemplar binding independently checked. Stored aggregate sums are numeric snapshots, not independently reverified from raw records; no factual or execution authority.

## Data and split protocol

Reuse locked CSA36 real WISDM and MHEALTH endpoint source/target shards (see RELATION_ORIENTATION_REPORT for official archives, authors, extraction and split manifests). WISDM 51 participants, actual coarse paired phone/watch actor/activity descriptors, not synchronous / independent truth; 12 fresh-previous CSA36 panels 24FIT/12CAL/15HELD actors, 12 known source contexts FIT and CAL, six wholly omitted HELD. MHEALTH 480 actual synchronized disjoint acceleration windows aggregated to120 actor/activity endpoints, six panels 5FIT/3CAL/2HELD actors, eight known and four wholly omitted. No data re-selection by HELD result. Every model uses identical FIT source/target normalization, globally selected ridge displacement fallback, explicit source pair context labels and matching target actor inventory. Controlled missingness applied **FIT only**, fixed seed: actual, random10%, random30%, source-asymmetric (remove half high-source-norm observations in alternating contexts), complementary context/actor halves (zero shared actor inventory across halves). No target-value-based missingness, no target audit opening prior to all source prediction commitments. Benchmark computes exact paired predictions for all eligible observed pairs (FIT min5 WISDM/min3 MHEALTH), global numerical fallback only for unallocated/insufficient or omitted contexts. Paired context CAL gate as CSA36, exact observed pair qualified only if ≥8 independent CAL actors and ≥80% directional success. Static unmatched and global fallback are numerical benchmarks, no direct pair authority. MHEALTH deliberately refuses all CAL qualification (3 independent actors).

## Real and controlled results

12 WISDM and6 MHEALTH panels ×5 availability modes ×11 methods ×3 scopes =2,970 summary rows; 1,452,550 WISDM +43,560 MHEALTH =1,496,110 arm-level relation predictions (repeated endpoint pairs/modes, not independent samples). Main exact parity **19,172/19,172** actor-mask/receipt/direct candidate checks across factorized, packed, hybrid, dense, raw exemplar models, including explicit refusal for empty intersections.

Mean numerical payload bytes and eligible pair counts, all admitted source/target identifiers separately charged:

| Dataset / FIT availability | classes | packed B | hybrid B | rounded dense B | hybrid available | dense at hybrid budget |
|---|---:|---:|---:|---:|---:|---:|
| WISDM actual | 5.0 | 5696 | 5542 | 6798 | 66 | 53.4 |
| WISDM random10% | 17.0 | 17569 | 17057 | 6798 | 66 | 66 |
| WISDM random30% | 23.8 | 19612 | 18832 | 6781 | 65.8 | 65.8 |
| WISDM source-asymmetric | 18.9 | 16865 | 16318 | 6626 | 64.3 | 64.3 |
| WISDM complementary | 4.2 | 2372 | 2324 | 3090 | 30 | 22.1 |
| MHEALTH actual | 1 | 554 | 554 | 1932 | 28 | 7.7 |
| MHEALTH random10% | 3.7 | 1742 | 1706 | 1829 | 26.5 | 22.3 |
| MHEALTH random30% | 4.7 | 1759 | 1710 | 909 | 13.2 | 12.7 |
| MHEALTH source-asymmetric | 4.7 | 1768 | 1732 | 414 | 6 | 6 |
| MHEALTH complementary | 2 | 565 | 565 | 414 | 6 | 6 |

Actual WISDM hybrid −18.5% encoded payload vs strong rounded dense, −37.9% vs strong revisable dense exact sum (8,921B); MHEALTH complete −71.3% vs rounded, −76.8% vs exact-sum (2,391B). Actual factorized original variable-width integer storage without packing was 6,774B WISDM/659B MHEALTH; packing/hybrid improves. Shared actor/source/provenance manifests dominate total memory for WISDM and cannot be omitted: actual canonical full hybrid wire34,010B vs rounded dense35,266B (−3.56%); actual MHEALTH4,643 vs6,022B (−22.9%). Actual raw exemplars WISDM27,112B vs hybrid5,542B. Hybrid retains only ~33.8 rare-mask raw endpoints of282.2 mean FIT actual; all complete MHEALTH sums, zero raw.

At identical actual hybrid budget, strongest FIT-CV utility dense table loses known relation availability and quality: WISDM hybrid RMS .792, direct11,454 relation rows, vs dense .814 and9,284; typed independent CAL coverage .512 vs .462. MHEALTH hybrid .358 vs strongest utility dense .511, 28 vs7.7 observed-pair entries. Static unmatched averages have very similar predictive RMS (WISDM actual.791 vs exact .792; random30 .795 vs exact .806), but are not paired estimands. Their actual WISDM pair displacement RMS mismatch .023, controlled random10 .066, random30 .138, source-asymmetric .117. Retaining exact paired inventory is an epistemic/measurement contract, not universal prediction gain. Complementary masks refuse cross-half pairs; WISDM only30/66 meet shared support, MHEALTH only6/28 at min3. No unmeasured endpoint filling. All exact representations same predictive coordinates, no new accuracy benefit over unlimited dense.

## Query, revision, adaptive storage and cold capsule

Actual WISDM numerical mean per pair query hybrid .083ms, packed .033ms, dense .0045ms, raw exemplar .429ms; hybrid uses fewer bytes but not faster dense. Request-local unique pair lookup measured separately, no retained pair cache. Actual hybrid cold restore ~3.73ms vs dense2.29ms; actual MHEALTH .45ms vs .55ms. No HKB/device/native throughput claims. Python logical numeric storage, mask caches and canonical binary wire accounted; no measured RSS.

Exact source-local repeated revision audit: 90 dataset/mode variants ×12 controlled same-availability endpoint value revisions; **124,618** exact pair comparison checks against strong incrementally revisable dense exact sums. Correctly rounded displacement and exact all bindings/actor groups agree; unaffected context pair receipts preserve binary64 bytes. Actual WISDM hybrid median .038ms vs strong dense-sum .083ms, factorized .045ms; one context aggregate/raw slot vs10.75 mean dependent dense pair slots, arithmetic exponent widening separately charged. Actual MHEALTH hybrid ~.026ms vs dense-sum.041ms (one vs7 slots). Caller-supplied old digest revalidated, stale/forged old refuses; no availability-change inference or proof of factual currentness.

Explicit measured-memory representation choice: readonly WISDM 60 variant panels selects dense38/hybrid22, mutable exact dense-sum36/hybrid24; all12 actual WISDM choose hybrid. MHEALTH readonly dense19/hybrid11, mutable dense-sum18/hybrid11/raw exemplar1; all6 actual hybrid. **9,586** exact pair checks of chosen representation. Selection setup charged, may be slower than using a known preferred representation. Memory-first explicit policy only; speed-first dense, packed often middle ground, no universal representation default.

Actual canonical wire roundtrip **14,379** exact pair checks, exact binary64 and all group/evidence bindings. Payload bytes exactly equal declared compact size, full manifest included. Corrupted/truncated/noncanonical envelope and wrong expected SHA refuse; cold numerical capsule has no verified aggregate provenance authority without actual current source observations.

## Reproduction

    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_factorized_relation_atlas --shards /path/csa36 > csa37.json
    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_factorized_relation_revision --shards /path/csa36 > csa37rev.json
    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_relation_storage_selection --shards /path/csa36 > csa37adaptive.json
    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_relation_atlas_wire --shards /path/csa36 > csa37wire.json

Repeat with actual CSA36 MHEALTH shard root. Compressed full summaries, source manifests, source-only prediction commitments and exact revision/cold audit included; no raw endpoint dataset committed.

Practical result: structured/shared availability can compress direct relation atlas without sacrificing exact pair evidence or coverage, with precise source-local revision. Fragmented missingness makes dense storage preferable; preserve adaptive explicit budget selection and exact refusal, not speculative global factorization.
212/212 complete atlas tests passed locally.
