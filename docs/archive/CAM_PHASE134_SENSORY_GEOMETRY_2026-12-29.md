# CAM Phase CXXXIV — source-relative angular confidence

**Status:** detached, actual native experimental read policy; no execution
permission, default change, G3, CUDA, or release claim.

## Localization and research

Phase CXXXIII recovered many native sensory owners from dense raw input
clusters using DEV-calibrated thresholds, but a severe HELD perturbation
admitted an unknown. Fixed modal fusion sacrificed coverage. Absolute
score gaps are not comparable for close versus distant resident anchors.

Relevant primary research: [Maximum Margin Multiclass Nearest Neighbors,
ICML 2014](https://proceedings.mlr.press/v32/kontorovichb14.html);
[Selective Classification for Deep Neural Networks, NeurIPS 2017](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html);
[AdaFace, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Kim_AdaFace_Quality_Adaptive_Margin_for_Face_Recognition_CVPR_2022_paper.pdf).
These motivate margin/abstention, not a claim of implementing these papers.

## Mechanism and scope

With unit raw query q and attested resident unit source anchors a_i,
s_i=q·a_i, d_ij=1−a_i·a_j. Select the strict raw-score winner i.
For all rival j, g_ij=s_i−s_j. Two geometry measures:

* Relative: min_j g_ij/d_ij. If q=a_i, this equals 1 mathematically.
* Bisector: min_j g_ij/sqrt(2d_ij), the minimum signed normal distance
  to the corresponding linear equal-cosine boundary on the unit input.

The closest decision boundary need not be the raw runner-up. Enforce
absolute score floor, absolute gap floor >=.005, strict top and
d_ij>1e−8 to every rival. A near duplicate or stale pinned owner scope
abstains. The bounded geometry registry is explicit, detached, CPU FP64,
built from verified resident raw vectors, and never modifies a native
learned source. No additional physical tick, search call, or generated
language token. The surrounding native sensory writer/address guard
still verifies the chosen stored row and entry. Normal native path unchanged.

## Fresh experimental protocol

* DEV 1987,1993; RESERVE 1997,1999,2003; no seed overlap.
* Width/load 32/32 and 128/64; IID Gaussian and four clustered centers
  with .45 perturbation; actual native DG/CA3 writer, 960 physical learning
  ticks. Unknown vectors drawn from the same generative family as known.
* All q panels are randomized; DEV noise 0,.35,.7,1.0; HELD the same plus
  unseen severity 1.3. Generated probe inputs, not semantic language.
* 1920 DEV and 14400 HELD physical read ticks, four matched HELD modes
  (fixed raw, matched calibrated raw, relative and bisector).
* DEV grid only: maximum correct with zero known errors and zero unknown
  admissions, tie break stronger score, absolute gap, then geometry floor.
  Freeze before HELD; identical saved DEV and result calibration.
  Uncompressed DEV checkpoint SHA256:
  a8cf07784a3bb127d768aed7fa0340219afacd5d33365eb38ddefba1b7117b42.
* 8 real near-duplicate writer events (two raw anchors differ by 1e−4
  per coordinate), four physical read comparisons; all abstained (both
  formulas; strict min separation). Scope mutation control also abstains.
* Raw archive SHA256 (uncompressed):
  6ea37aac3844c61758a59582dfeb0925408bd548a9bfc3c0583d2bdea439ac58.
  Frozen runtime source SHA256:
  6d7988038dd11d25e39d8dbfe6d66538d0a726812ec965468cf0dbf60c93bebc.
  Independent audit replays all grid candidates, all physical decisions,
  actual input/writer/output digests, independently calculates cosine and
  squared Euclidean chord. Maximum errors 5.55e−16 and 6.22e−15.
  Mathematically tied relative-rival identities may diverge at FP64
  rounding; audit independently verifies the reported minimizer attains
  the minimum, rather than imposing another arbitrary ordering.

## DEV calibration (1536 known, 384 unknown)

| Candidate | Grid | Admissible | Score/gap/geometry | Correct | Wrong | Unknown admitted |
|---|---:|---:|---|---:|---:|---:|
| Raw |81|44|.7/.1/—|1113|0|0|
| Relative |576|446|.7/.025/.5|1242|0|0|
| Bisector |576|430|.5/.05/.2|1144|0|0|

## Actual HELD decisions (2880 known, 720 unknown per arm)

| Candidate | Correct | Known wrong | Unknown admitted | Known abstain | Cluster correct/1440 | IID correct/1440 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed raw .75/.20 |920|0|0|1960|5|915|
| Matched calibrated raw |1713|0|0|1167|657|1056|
| Relative |1913|1|0|966|913|1000|
| Bisector |1977|0|3|903|614|1363|

Within the four DEV severities on untouched reserve (2304 known and
576 unknown per arm), correct counts 913/1667/1870/1736 respectively,
all zero invalid admissions. Relative gains 203 (+12.18%) over the
matched raw method at these severities, with 256 additional cluster
correct across all severities. Its one wrong known decision is only
at the novel 1.3 cluster severity. Bisector's three unknown
false admissions occur only at 1.3 (one cluster, two IID).
Raw calibration remained fully abstaining on incorrect/unknown in this
particular population. Zero observed errors is not a general guarantee.

## Scientific decision

Geometry improves coverage especially in dense source clusters; the
relative/bisector modalities favor different density regimes, but both
suffer a severe-shift tradeoff. No new default/live policy admission.
The next promising question is a complementary *radial novelty*
criterion: direction vs competitor is not sufficient if query is far
from even the winning source. Fresh DEV and reserve only, compare
geometry with a local resident-spacing normalized radial distance.
Relevant motivation: [OOD with Deep Nearest Neighbors, ICML 2022](https://proceedings.mlr.press/v162/sun22d.html);
[Conformal Risk Control, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html).
No distribution-free claim under these correlated physical panels
and deliberately shifted noise.

## Verification

17 focused tests, 3688 CPU tests (8 skipped, 15 subtests), 1006
NightLab tests passed. No native default change.
