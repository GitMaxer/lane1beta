# PURPLE · Bounded redundancy for hybrid ordinal anchors (detached)

The hybrid page from `HYBRID_PAGES_PURPLE.md` has a real reliability weakness: systematic ordinal anchors occupy disjoint coordinates, so a known missing anchor refuses the whole page even when sufficient distributed triangle data survives. This experiment evaluates alternative codecs on the **same source-qualified slot layouts, geometry width, payload and serialized seal cost**. No runtime changes and no new factual authority.

## Mechanisms

1. `stock-simplex`: actual existing HKB bound erasure solver (`erasure.restore(...,simplex=True)`) with three affine free values per facet. `systematic-affine`: actual strong baseline from the same existing `erasure._systematic` reproducible Gaussian parity on all 3n affine coefficients. `hybrid-affine`: original systematic ordinal + distributed triangle channel, but using the known unit-sum simplex tangent during known erasure recovery. Its clean representation is the original hybrid (except floating rounding order).
2. `parity-contiguous`: reserve `r = floor(width/3)−n` rows, splitting width into n systematic integer ordinal coordinates, r modular ordinal parity coordinates, and `width−n−r` relational rows. The r×n Cauchy matrix over **GF(257)** has `Pij=(n+i−j)⁻¹ mod 257` with disjoint row/column evaluation sets. All square minors are nonsingular. Ordinals 0–63 are encoded directly and parity symbols 0–256 exactly; finite-field elimination reconstructs erased ordinals only if sufficient surviving parity and all live parity equations agree. This gives a mathematical guarantee of up to r **known erasures in the ordinal subcode**, not the whole mixed page. Missing relation rows still require a separately conditioned exact simplex solve. The reserve is fixed by width/facet count, never by held-out answers.
3. `parity-striped`: deterministic balanced stripe placement of direct and parity symbols in the physical signal, leaving relational rows ordered. `parity-interleaved`: same ordinal stripe, deterministic seed-derived permutation of relation rows to alleviate contiguous Walsh-row losses. Same byte payload/checksum structure and same underlying geometry up to permutation. Neither strategy has universal recovery under every burst.
4. `joint-anchored`: a different pooled-redundancy comparator without dedicated ordinal parity rows. The n direct levels are duplicated as bound relational-channel coefficients in the remaining rows. For clean reading, subtract known direct levels and solve 2n triangle tangent coefficients. For missing direct levels, append **only the missing level columns** to the tangent solve using every surviving relation row. Interleave direct anchors and scramble relation rows by seed. It pools spare capacity rather than reserving it for a single modality. It has no MDS guarantee and uses full measured rank/condition/residual gates.

### Strict admission and failure boundaries

`PageSeal.capture()` independently obtains legitimate current source facts, encodes an admitted page and verifies the clean recovery. The seal contains only ordered source slot address/mask/proof, owner namespace/epoch, codec settings and raw/metadata hashes—**not original field values or original signal bytes**. `decode_page(slots,cfg,damaged)` is source-free and returns only a geometric candidate. Only NaNs designate known erasures; infinities, bad shape/dtype, invalid integer symbols, insufficient rank, condition >32, residual >1e−8 or inconsistent parity refuse. The source verifier is invoked only after a complete decoded candidate reproduces all surviving coordinates, then compares every current slot proof and full field to independent Atlas facts. Unknown corruption is never located/corrected using Atlas values. A valid malicious alternative codeword may be geometrically valid but must refuse as `source_mismatch`. A raw SHA mismatch without any known erasure refuses bitwise unmarked corruption before decoding. In mixed erasures, no claim of byte-perfect FP64 restoration; residual and source equality are numerical to 1e−8. No general cryptographic detection of changes below that tolerance or malicious arbitrary process/source compromise. Rehashing an untrusted seal through data replacement does not attach its validated marker; it is rejected. Independent unaffected pages remain readable after corruption of another; after any owner epoch change, older seals are stale, including untouched pages. No recovery writes a fact.

## Matched panel, serialized cost and operator cost

Three new seeds 20707/20719/20731 × 24/48/60 paired facets × 256/512 width =18 source-backed pages. Each load produces 6/12/15 distinct addresses with four facets (vertices or soft mixtures) and two declared supporting groups per address; same exact page layout in the seven codecs. Some dense detached page layouts would be split by normal stock packing (this tests codec geometry, not production page admission density). Widths reuse the same worlds, not double independent samples.

Each codec/page has 42 benign tests: clean; random erasure and contiguous/wrapped bursts at 12.5%,25%,37.5%,50% (four masks each); prefix-anchor and stripe-anchor loss at 1,4,half,all direct positions (same physical coordinates across methods); prefix covering `floor(width/3)` coordinates. Six adversarial tests: two unmarked single-coordinate changes, two known+unmarked corruption events, and two valid alternate codeword attacks (clean and known erasure). For each matched page all seven sealed representations have exactly identical serialized bytes. Example seed20707 at 48 facets: 3,924 B (256D) or 5,972 B (512D), including 1,876 B directory+seal and 2,048/4,096 B FP64 payload. Existing stock whole-generation memory on this same one-page fixture is 3,859/5,907 B, existing hybrid 3,907/5,955 B: detached per-page seal costs **+65 B vs stock / +17 B vs hybrid** here, common across every recovery control. No extra persistent parity payload or stored parity matrix. Temporary matrices are not free: for n facets, Cauchy parity allocates `r*n*8` bytes, relational full matrix `(width−n−r)*3n*8` plus its 2n-column tangent, joint anchored `(width−n)*4n*8` plus `2n+k` reduced solve (k missing ordinals). Stock full matrix `width*4n*8`, strong systematic `width*3n*8`. Shared inverse table 257×8 B. Additional transient NumPy/BLAS workspaces and Atlas journal not counted in serialized cost. Source verification covers every page slot, so these are **whole-page recovery times**, not single-address inference latency.

### Recovery and corruption outcomes

| Codec | benign recovered /756 | adversarial refused /108 | geometrically valid but wrong adversarial candidates |
|---|---:|---:|---:|
| stock-simplex | 637 | 108 | 36 |
| hybrid-affine | 133 | 108 | 18 |
| parity-contiguous | 528 | 108 | 35 |
| parity-striped | 599 | 108 | 35 |
| systematic-affine | 656 | 108 | 36 |
| parity-interleaved | 601 | 108 | 34 |
| joint-anchored | 629 | 108 | 36 |

All admitted benign fields match source values within threshold (observed maximum absolute FP64 error 1.055×10⁻¹⁴). No codec admitted a wrong or adversarial page. Geometric candidates alone accepted some malicious alternate codewords, demonstrating why the source gate is necessary. Clean unmarked corruptions are refused via exact raw signal hash; mixed corruption usually fails geometric consistency, while fully valid changed codewords are refused by source witness check.

| width | paired facets | stock | hybrid | contiguous | striped | systematic | interleaved | joint |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 24 | 126/126 | 28/126 | 108/126 | 126/126 | 126/126 | 126/126 | 126/126 |
| 256 | 48 | 88/126 | 15/126 | 66/126 | 71/126 | 98/126 | 72/126 | 80/126 |
| 256 | 60 | 45/126 | 9/126 | 29/126 | 24/126 | 54/126 | 26/126 | 45/126 |
| 512 | 24 | 126/126 | 27/126 | 117/126 | 126/126 | 126/126 | 126/126 | 126/126 |
| 512 | 48 | 126/126 | 27/126 | 107/126 | 126/126 | 126/126 | 126/126 | 126/126 |
| 512 | 60 | 126/126 | 27/126 | 101/126 | 126/126 | 126/126 | 125/126 | 126/126 |

Targeted categories by width (random and burst each 144, anchor families each 36, ordinal-prefix 9):

| width | test | stock | hybrid | contiguous | striped | systematic | interleaved | joint |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 256 | random | 89 | 1 | 77 | 77 | 96 | 75 | 86 |
| 256 | burst | 89 | 42 | 57 | 74 | 97 | 78 | 84 |
| 256 | prefix-anchor | 33 | 0 | 27 | 31 | 35 | 32 | 33 |
| 256 | stripe-anchor | 33 | 0 | 33 | 27 | 35 | 27 | 33 |
| 256 | ordinal-prefix | 6 | 0 | 0 | 3 | 6 | 3 | 6 |
| 512 | random | 144 | 0 | 142 | 144 | 144 | 144 | 144 |
| 512 | burst | 144 | 72 | 102 | 144 | 144 | 143 | 144 |
| 512 | prefix-anchor | 36 | 0 | 36 | 36 | 36 | 36 | 36 |
| 512 | stripe-anchor | 36 | 0 | 36 | 36 | 36 | 36 | 36 |
| 512 | ordinal-prefix | 9 | 0 | 0 | 9 | 9 | 9 | 9 |

### Timing (median per page, ms; shared CPU, one BLAS thread)

| width | method | clean geometry | clean admission | recovered erasure admission | capture |
|---:|---|---:|---:|---:|---:|
| 256 | stock-simplex | 4.218 | 7.034 | 5.238 | 6.484 |
| 256 | hybrid-affine | 3.419 | 5.679 | 2.483 | 5.811 |
| 256 | parity-contiguous | 2.996 | 5.461 | 2.909 | 4.637 |
| 256 | parity-striped | 2.680 | 4.684 | 2.928 | 4.471 |
| 256 | systematic-affine | 3.457 | 5.400 | 4.533 | 5.262 |
| 256 | parity-interleaved | 2.695 | 4.667 | 2.813 | 4.681 |
| 256 | joint-anchored | 2.723 | 4.784 | 3.651 | 4.594 |
| 512 | stock-simplex | 5.844 | 8.252 | 6.937 | 8.815 |
| 512 | hybrid-affine | 3.363 | 5.599 | 5.190 | 5.428 |
| 512 | parity-contiguous | 3.251 | 5.308 | 5.413 | 5.788 |
| 512 | parity-striped | 3.169 | 5.436 | 5.494 | 5.253 |
| 512 | systematic-affine | 5.425 | 7.550 | 6.686 | 7.579 |
| 512 | parity-interleaved | 3.330 | 5.738 | 5.921 | 5.551 |
| 512 | joint-anchored | 3.618 | 5.857 | 5.995 | 6.028 |

Recovered-erasure medians at 256D can select different success subsets; do not infer comparative speed solely from them. At 512D the stock, ordered striped, systematic and joint codecs have identical 378/378 success sets: ordered stripe clean page admission 5.436 ms versus stock 8.252 and systematic 7.550 (28% faster than the strongest systematic control on this panel); matched successful erasure admission 5.494 versus 6.937/6.686 ms. The latter is 17.8% faster than systematic for these measured pages. This conditional 512D result is the reason to retain an optional parity-striped lab codec. At 256D medium/dense layouts, disjoint parity reduces recovery versus strong mixed redundancy; the joint-anchored channel mitigates but does not beat the strongest systematic. Scrambling sometimes helps a burst and sometimes worsens rank; no universal preference. Do not select codec from observed test performance: future admission must use explicit layout/conditioning, source constraints and prespecified workload erasure model.

### Independent exact ordinal subcode capacity

Three additional seeds 20903/20909/20921 × two widths × contiguous/striped-shuffled (48 facets; r=37 at 256D, r=122 at 512D). Eight random actual ordinal-subcode erasures at r−1/r/r+1 per panel. The relation channel is intact. Recover **96/96 at r−1 and 96/96 at r**; refuse **96/96 at r+1**. Add one unmarked valid symbol change among surviving ordinal coordinates with r−1/r known losses: refuse **192/192** in this panel. That is not a general unknown-error coding guarantee; at the MDS capacity no extra redundant symbols need remain. Source verification remains mandatory. An independent exhaustive toy finite-field test (n=5,r=3) verified every 93 erasure mask of ≤3 losses.

**38/38 combined focused tests** (8 new). Tests include actual direct-level loss, GF exhaustive bounds, parity+interleave burst, pooled all-direct anchor recovery, valid alternate source mismatch, source-free decoder, seal rehash rejection, bad numeric packets, foreign page substitution and independent unaffected page behavior.

**Decision:** optional sealed 512D ordinal-parity experiment for robust direct-level retrieval and whole-page CPU recovery; pooled anchored option recovers most old hybrid failures and remains a research comparator. At equal overall geometry the current strong systematic control still wins global benign success (656 vs joint629/756, striped599/756); no universal robustness or speed claim and no runtime promotion. Keep both old baseline and strict source authority; future adoption must account for source-index/refresh costs and full workload fault distribution.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest experiments.knowledge_core_unification.hkb.test_distributed experiments.knowledge_core_unification.hkb.test_hybrid_pages experiments.knowledge_core_unification.hkb.test_budget_pages experiments.knowledge_core_unification.hkb.test_fast_budget_pages experiments.knowledge_core_unification.hkb.test_hybrid_erasure_codec -q
python -m experiments.knowledge_core_unification.hkb.hybrid_erasure_benchmark
python -m experiments.knowledge_core_unification.hkb.hybrid_erasure_capacity
python -m experiments.knowledge_core_unification.hkb.hybrid_erasure_collect
```

No native Ziwago, natural free response, EOS or GPU experiments in this subwave. Stored source checks do not prove semantic acquisition; corruption recovery is a codec/lifecycle research result. Preserve stock/systematic baselines. No runtime promotion.
