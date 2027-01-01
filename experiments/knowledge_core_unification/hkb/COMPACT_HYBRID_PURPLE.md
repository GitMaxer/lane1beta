# Purple: source-qualified compact 256D/512D hybrid pages (P5)
Research reference only. No native runtime, GPU, defaults, source mutation API or production activation.

## Question and method

Is a 64-bit floating-point number per geometric coordinate necessary? Direct
ordinal anchors are genuinely integers 0–63; encode them in six bits rather
than approximate scaled floats. In the relational channel, the fixed Walsh
geometry has entries ±1/sqrt(effective width). For source-independent read,
store a known codec tag and reconstruct the vector before the same conditioned
decoder. Fixed-point quantum is 2^-29. For lattice-correlated observations,
test integer coordinates at the fixed 42x63 denominator after normalization;
common integer GCD and byte-size choice (1/2/4) plus bounded zlib compression
remove repeated factors and repeated symbols. Also test FP32, FP64, byte-shuffle
lossless FP64 compression, and FP32 plus explicit residual bitmap/FP64 correction
for coordinate errors >1e-11. The latter is a strong *tolerance* residual, not
asserted bit-identical when correction was omitted. The adaptive policy selects
the shortest serialized candidate passing strict source acquisition, never
fitting scale on held queries. Non-admission cannot become evidence.

The strong controls are identical bound geometry (stock source layout), and
packed flat exact address memory with two independent simplex coordinates,
third reconstructed from the simplex constraint, plus 6-bit ordinal. All
three have access to **all** representation codec options. Bound quantized
control permits fixed 1e-6 ordinal snap tolerance in the solver (original
strict ordinal tolerance unfairly rejected quantized stock), but exact source
ordinal and the complete 1e-8 factual gate remain mandatory. No approximate
unobserved field, missing mask, or alternate ordinal may be admitted. Admission
is not bit-equivalence of float arrays; it is exact mask/ordinal and the
existing source numeric tolerance. Actual source journal remains unchanged.

For every read, source-free decode precedes independently rechecking every
slot proof and the complete source field. Metadata includes owner namespace,
geometry, binding seed, source slot keys/masks/proof fingerprints, payload
digest and seal. Rehashed substitutions fail, and even an alternate geometrically
valid ordinal with a deliberately compromised in-memory seal is refused by the
source gate. Page-local source validation lets an unchanged page survive
unrelated corrections. Global current-generation semantics are NOT claimed:
there is no independently validated global directory here. A simultaneous
change during a read refuses using epoch comparison. No source-free read
authority is introduced.

## Matched panel

Three independent seeds 21101/21107/21113; each with actual typed HKB source
for 18 identities, paired independent witness groups, six context groups,
mixed masks (1,3,7,9,13,16 at 256D; 1,4,11,15,21,30 at 512D), and one of three
source regimes: correlated simplex permuted lattice, sparse vertex, continuous
high-entropy Dirichlet. Layouts are split by baseline FP64 geometry qualification
before candidate selection; every codec then sees *exactly* those same pages.
18 worlds, 122 matched pages, 3,537 factual facets per codec on initial acquisition.
No separate native response/EOS claims.

| Geometry | FP64 serialized bytes | Adaptive bytes | Recovered facets | FP32-only admitted pages |
|---|---:|---:|---:|---:|
| Hybrid | 423,863 | 143,328 | 3,537/3,537 | 1/122 |
| Stock bound | 449,454 | 186,769 | 3,537/3,537 | 0/122 |
| Packed flat | 127,823 | 83,432 | 3,537/3,537 | 36/122 |

Hybrid adaptive reduces same-layout FP64 bytes 66.2% and beats adaptive stock
23.3%, **but loses to packed flat by 71.8%**. All three charge the same 68,526B
summed page metadata and source fingerprints; payload totals respectively
74,802, 118,243 and 14,906B. The common actual Atlas journal is additionally
required and measured (24,857–55,978B per world after revision/revoke; not
multiplied per page or treated as eliminated by compression). Add the same
source journal/storage to all arms for complete budgets. Python object/Atlas
indexes are shared and not included in wire footprint. Traced working allocation
on the final page per world: hybrid build/read 770,057–2,523,432 /
756,989–2,494,493 B; stock 642,354–2,199,657 / 627,667–2,171,956 B; flat
306,973–312,906 / 20,359–32,643 B. Tracemalloc-visible allocations (including
NumPy-managed arrays), not full process RSS or external LAPACK workspace.
Geometric joint solving still needs substantial scratch despite compression.

| Regime / D | Hybrid FP64 | Adaptive hybrid | Adaptive stock | Packed flat |
|---|---:|---:|---:|---:|
| correlated 256 | 53,227 | 15,961 | 20,255 | 12,483 |
| correlated 512 | 121,922 | 23,194 | 33,041 | 14,304 |
| sparse 256 | 44,781 | 13,896 | 19,130 | 11,850 |
| sparse 512 | 79,548 | 16,472 | 26,211 | 12,138 |
| entropy 256 | 44,818 | 28,150 | 29,572 | 15,010 |
| entropy 512 | 79,567 | 45,655 | 58,560 | 17,647 |

Adaptive hybrid chose rational-GCD for all correlated/sparse pages (86),
fixed32 for all 36 high-entropy pages. Worst admitted source-coordinate
error 2.529e-9; exact ordinal/mask checked separately for every row. Sparse
vertex hybrid error exactly zero; correlated max ~3.1e-15. All hybrid fixed32
pages passed; stock fixed32 107/122. FP32 failures are refusals, not incorrect
admissions. FP32+residual often exceeds FP64 size; lossless byte-shuffle still
helps correlated content and some stock fallback. Raw data retains all failures,
mode choices, timings and allocations.

Equal per-world hard wire byte cap (same source index/journal additive):
no held-query labels accessed; deterministic exact page coverage knapsack with
page facet counts only. Under each world's packed-flat complete cap, packed
flat covers 3,537 facets, hybrid 2,716, stock 2,113. Under each world's
hybrid-complete cap, hybrid and flat cover 3,537, stock 2,996. No claim
that every representation has equal coverage at equal RAM; this is the
measured tradeoff. This admission experiment excludes pages that do not fit
rather than inventing additional content. The corpus is synthetic source data,
not learned Ziwago snapshots.

## Local correction/revocation

In every world revise one actual typed source and revoke both witnesses of a
different identity. All 36 affected prior pages per adaptive geometry refused
before refresh. All 86 unrelated pages per adaptive geometry read the exact
same persistent payload, without reconstruction. 33 affected pages rebuilt
and admitted; 3 pages became empty after revoking their sole identity, not
failed recovery. Local masks/provenance checked on each reread. No whole-body
atomic refresh/indirection or runtime lock is implemented.

Read time generally comparable to uncompressed hybrid; 512D entropy median
5.72→4.89ms in this shared single-BLAS-thread panel, but sparse 512D
4.84→4.94ms. No robust latency claim. Retain the codec only as an optional
detached lab method; packed flat is the strongest storage baseline and
compact geometry still incurs high scratch.

## Reproduce

From repository root, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m
experiments.knowledge_core_unification.hkb.compact_hybrid_benchmark`, then
`python -m experiments.knowledge_core_unification.hkb.compact_hybrid_collect`.
Raw `compact_hybrid_results.json` and summary `compact_hybrid_summary.json` are
plain inspectable JSON. Unit tests `test_compact_hybrid.py` cover geometry-only
decode, packed ordinals, exact source checks, local correction/revoke,
bounded decompression, residual, rehashed substitution, and valid alternate
ordinal refusal. Existing erasure, fast budget planner, budget/hybrid,
affine and distributed tests are run alongside. This is not an erasure/corruption
resilient wire codec without a valid full payload hash; no partial decode.
