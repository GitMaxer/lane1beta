# Purple HKB — role-cued resonator and bounded exact competitor certificate (01 Jan)

## Background and scope

[Frady et al. 2020](https://arxiv.org/abs/2007.03748) factor bind-products through recurrent superposition cleanup, avoiding direct enumeration in the update. [Renner et al.](https://arxiv.org/abs/2208.12880) use hierarchical complex VSA/spiking phasors to handle noncommuting geometric transformations; their hierarchical architecture motivates constrained role-conditioned candidate searches, but this experiment does not simulate their phasor neurons. [P192](../purple_vsa2_resonator_p192/REPORT.md) already shows a NO-GO: 171/192 single/perturbed five-factor source-derived products correct, 34/96 false single proposals in ambiguity, slower than exact factored search. Our independent cycle asks whether a legitimate externally provided role constraint repairs this result, and whether bounded workspace can preserve the *global* competitor certificate of P192's exact search.

The HKB-04 [BOUND](../hkb/BOUND.md) solves a different question: joint linear unbinding of known address and mask columns, returning numerical facet distributions with exact Atlas support; it neither solves nor needs unknown factor enumeration at that stage. Its known-address report is 144/144 correct per width and 90/90 retention across three worlds with flat fields equally correct. This proposal-only sidecar does not substitute for HKB reading/Atlas authorization and does not establish a speed or accuracy gain for actual HKB. No native Flat state, physical ticks, speech, EOS, W, learning or production defaults tested here. All our data in this directory are seeded synthetic bipolar dictionaries; no biologic claims.

## Baselines

- Exact cached Cartesian products; in the original blind three-factor panel 12 × 10 × 12 candidates, fully known dictionaries and no source-authority grant. Flat live evidence subset is an independent restriction and is not the same search space; correction/revocation updates that subset before each query.
- Role-conditioned reference computes all 24 × 16 products via a single factored matrix; first role provided to both algorithms, including unknown and noise.
- Certificate comparator reproduces P192 integer formula with synthetic 8 × 8 × 6 × 4 × 3 = 4,608 candidate factors. Reference supports exact global top score and runner-up. P192 uses thresholds in raw dot-product units; we convert these to equivalent normalized-cosine scale for parity. Not the source-derived P192 fixture: no canonical BPE vectors used.

## Recurrent results (NO-GO)

Blind three-factor, 3 independent seeds, 36 queries per width/mode, 32 starts, up to 12 sweeps. Each attractor is a separate tuple, only geometrical candidate not evidence.

| D | known | noisy | both ambiguous tuples | composition | new context | noise refused |
|---:|---:|---:|---:|---:|---:|---:|
|256|22/36|20/36|19/36|29/36|32/36|36/36|
|512|29/36|28/36|14/36|25/36|29/36|36/36|

Exact all-product reference returns both true tuples among its top three in all 36/36 non-noise tests per mode/width. The recurrent method is ~2 ms in this CPU setup vs cached exact 0.07–0.11 ms. Hence no performance or quality adoption. Recurrent status is proposal/uncertain/ambiguous/refusal; candidate evidence lists are independent caller-provided support context, never a proof. Missing a competing attractor is possible even with converged starts.

Role-cued experiments are independent fresh seed wallets, 48 queries per width/mode, 4/8/16 starts, total 1,440 records but repeated start policies are correlated. At 16 starts: D256 known 47/48, noisy 46/48, ambiguity both 33/48; D512 known 48/48, noisy 48/48, ambiguity both 35/48. Both widths refuse all 48 noise trials. The exact role-conditioned matrix finds all true tuples in top three for known, noisy, ambiguity and unknown; medians 0.024–0.028 ms vs recurrent 0.8–0.93 ms. Role constraints improve coverage but do NOT rescue recurrence as a replacement. A single discovered candidate with a large local margin is not a certified globally unique solution.

## New candidate: bounded-memory exact competitor certificate

The certificate enumerates every admissible Cartesian tuple by streaming split-factor blocks, without persisting the full concatenated product dictionary or score matrix. Memory cap covers conservative explicit numeric workspace estimate; input codebooks and Python/BLAS allocator overhead excluded and must be considered separately. It precomputes sum-of-role-group cardinalities, selects split near equal cardinality, refuses before search where total hypotheses exceed max_pairs, and refuses if workspace is insufficient. Every completed score block contributes its exact top 2; retain global top 2. A missing competitor cannot disappear because of convergence or random initialization. Supports externally attested fixed role indices. A strictly bounded integer bipolar score path (D·max absolute input <32767) avoids int16 overflow and permits smaller numeric buffers; general finite float inputs use FP64. Conservative 1e-10 numerical guard refuses boundary cases. Certificate status `certified_proposal` certifies only geometry of the enumerated domain, not semantic truth, identity of an actual source, memory write or permission. No API performs any write or changes M.

Matched synthetic P192 5-factor panel: 2 seeds × 24 queries × 3 modes × 2 widths = 288 distinct cases, each replayed at two RAM caps, giving 576 matched comparisons. Both exact policies return 192/192 clean and 10% flip single proposals, 96/96 deliberate ambiguity refusals per budget pooled over width. Score and decision parity 576/576. All 4,608 tuples examined per call. Strong exact P192-style reference stores int16 factor product matrices, computes integer dots; we compare normalized equivalents. Median times and explicit numeric estimates include both product buffers, query and score workspace, but not Python/NumPy/BLAS allocator overhead or Python tuple directories, so not peak RSS.

| D | Numeric budget | P192-style explicit numeric reference bytes estimate | Certificate workspace upper estimate | codebook bytes (both) | median reference ms | median certified ms |
|---:|---:|---:|---:|---:|---:|---:|
|256|64 KiB|111,616|64,608|14,848|0.810|1.601|
|256|256 KiB|111,616|90,368|14,848|0.810|1.328|
|512|64 KiB|214,016|65,256|29,696|1.568|2.804|
|512|256 KiB|214,016|169,216|29,696|1.568|2.121|

Reference estimates account for cached A/B matrices, temporary A·q and a score matrix; not peak memory or all overhead. Certificate workspace includes explicit numeric slack for temporaries; these caps do not promise total process memory. Smaller workspace comes at extra compute from regenerating product blocks. NO claim of faster retrieval; candidate for installations with severe workspace constraints and uncertain recurrent proposal, where exact P192-style all-product matrix is otherwise unaffordable. No default, integration or native eligibility claim.

## Reproduction

Run from this directory:
```bash
OPENBLAS_NUM_THREADS=1 python -m unittest -q
OPENBLAS_NUM_THREADS=1 python benchmark.py > results.json
OPENBLAS_NUM_THREADS=1 python cue_benchmark.py > cue_results.json
OPENBLAS_NUM_THREADS=1 python certificate_benchmark.py > certificate_results.json
```
13/13 focused tests including exact score parity, ambiguity, fixed role, budget and workspace refusal, empty/nonfinite and deterministic recurrence. No global mutable state. Attach M generation/receipt pins and current source-authority verification externally before real HKB routing; this module cannot authenticate external evidence.
