# CAM CXXXIII — calibrated actual sensory modality confidence

Experimental target-blind source admission on the exact native sensory
owner. No LLM/RAG, target injection, inferred address, live activation or
G3. The acquisition input is generated, not a human sensory corpus.

Prior raw source anchors excel on independent random stimuli, but fixed
margin is likely overconservative in dense clusters. Measure real native
EC/DG/CA3 cue reliability. For each attested resident source compare actual
pre-grid input cosine, actual EC cosine, DG and CA3 positive-support Jaccard
(transformed to [-1,1]; no joint activity = no evidence). Convex weights
with raw weight >=.5, maximum score and strict runner-up margin. The
source row/address/payload owner guard remains authoritative. Select only
on development owners, reject every development wrong or unknown admission,
then freeze before any reserve acquisition. Raw-only calibration receives
the identical threshold/margin grid, so lowering its threshold is not
misattributed to modal fusion. Sources: [statistical sensory integration](https://www.nature.com/articles/415429a),
[selective classification](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html),
[conformal risk control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html).
This finite DEV search is not a formal conformal guarantee.

Frozen runtime source `49c13da371b692aa851215f2b1c56dc195a60efeb54c3cd423073ee5ecfcf56f`.
Raw uncompressed SHA-256 `7c7ad016fd3dfb2a8f89522a8c6fc5e155c0faebe748df30c4fbf9ea0db86b7a`.
DEV seeds1913,1931, disjoint reserve 1949,1951,1973. Width/load 32/32 and
128/64, IID and four-cluster inputs, new unknown exemplars from same
distribution (same cluster centers for clustered unknowns). Randomized
common query order per fixture/noise, noise0/.35/.7 in development, extra
1.0 shift held only. 960 actual source write physiological steps in 20
owners, 1,440 DEV actual read ticks + 8,640 held actual read ticks
(2,880 per arm). Actual native CA3 writer selected only via the already
attested native source. All outputs have real receipt, bank, and clock.
Independent audit recomputes all modal scores from recorded actual sensory
witness arrays and bank, max absolute error 6.66e-16, validates source
output bits/digests, threshold selection, all held counts.

## Frozen development selection

| Control | Grid candidates | DEV safe candidates | Known correct/1152 | Wrong | Unknown/288 |
|---|---:|---:|---:|---:|---:|
| Raw-only | 63 | 42 | 984 | 0 | 0 |
| Fusion | 630 | 537 | 955 | 0 | 0 |

Raw selected score .6, margin .1. Fusion selects (.9 raw,.1 EC,0 DG,0 CA3),
same score/margin. Development already favors raw alone by 29 correct;
no candidate retuning on reserve.

## Reserve results (actual physical decisions)

| Mode | Correct/2304 known | Wrong | Unknown admitted/576 | Known abstain |
|---|---:|---:|---:|---:|
| Raw fixed .75/.20 |929|0|0|1375|
| Calibrated raw |1769|0|1|535|
| Calibrated modal fusion |1619|0|0|685|

Clustered known counts/1152 across four noise levels: fixed28,
calibrated raw644, fusion555. IID known counts/1152: fixed901,
calibrated raw1125, fusion1064. On clean clustered input fusion restores
288/288 vs calibrated raw260/288. On noisy clusters .35/.7/1.0 fusion
178/63/26 vs raw228/110/46. At IID severe noise1.0 fusion201 vs raw261
vs fixed55. Calibrated raw's one unknown false admission occurs only
under held noise1.0 clustered shift; in-distribution reserve it admits
zero unknowns. Fusion's observed zero incorrect/unknown comes at
150 fewer correct than calibrated raw. On shared in-distribution
noise0/.35/.7, raw admits 1462/1728 and fusion1392/1728, both zero
wrong/unknown. This is a risk/coverage tradeoff, not proof of superior
fusion nor general safety. DG/CA3 weight grids did not win DEV selection.

## Decision and next hypothesis

Do not activate static fusion. Calibrated raw reveals a large coverage
gain in dense clusters, but the severe-shift false admission blocks
unqualified promotion. The geometry of a candidate's own nearest rival
may matter more than fixed modal averaging. Next use actual resident
source angular separation to normalize the gap (and preserve absolute
near-tie guard), fit only fresh dev including harder unknown cases,
then evaluate independent held clusters/unknowns. No retrospective
tuning on these reserve results.

## Verification

Frozen source SHA-256: `49c13da371b692aa851215f2b1c56dc195a60efeb54c3cd423073ee5ecfcf56f`.
Uncompressed archive SHA-256: `7c7ad016fd3dfb2a8f89522a8c6fc5e155c0faebe748df30c4fbf9ea0db86b7a`.
Independent native witness audit passed; 13 focused tests, 3684 CPU
passed (8 skipped, 15 subtests), 1006 NightLab passed.
