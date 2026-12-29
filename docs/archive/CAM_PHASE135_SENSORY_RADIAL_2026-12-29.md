# CAM Phase CXXXV — radial novelty and angular confidence

**Status:** detached default-off research, no live execution admission,
G3/CUDA/production claim. The actual native sensory owner read and
source writer guards remain intact.

## Research and mechanism

Phase CXXXIV's relative angular margin gained dense-cluster coverage
but one wrong source was accepted at a stronger unseen perturbation.
The bisector had three false unknown admissions. An angular gap alone
does not measure whether the query is close to the winning anchor.

Sources: [Sun et al., OOD Detection with Deep Nearest Neighbors,
ICML 2022](https://proceedings.mlr.press/v162/sun22d.html);
[Lowe, Distinctive Image Features from Scale-Invariant Keypoints,
IJCV 2004](https://home.cis.rit.edu/~cnspci/references/dip/feature_extraction/lowe2004.pdf);
[Zelnik-Manor and Perona, Self-Tuning Spectral Clustering,
NeurIPS 2004](https://papers.nips.cc/paper/2004/hash/40173ea48d9567f1f393b20c855bb40b-Abstract.html);
[Breunig et al., Local Outlier Factor,
SIGMOD 2000](https://www.dbs.ifi.lmu.de/Publikationen/Papers/LOF.pdf).
These motivate query ambiguity and variable local densities; no claim
of importing these algorithms or any fitted external model.

Let q and a_i be unit query and resident actual input anchor; d=1−cos
(squared chord/2). Winner i is strict raw cosine top. Three novelty
scores:

* nearest: d(q,a_i)/min_{j≠i}d(a_i,a_j)
* third: d(q,a_i)/third-smallest_{j≠i}d(a_i,a_j)
* query_second: d(q,a_i)/d(q,a_runner-up).

Lower is better. Joint candidate requires absolute score and gap, the
CXXXIV geometry criterion, and one radial cap. A true strict geometric
top and nondegenerate resident separation remains required. Scope checks,
known source digest, and near-duplicate abstention are inherited. No
learned change, no extra tick, no target. The nearest cap 0.25 has a
simple half-nearest-chord interpretation by triangle inequality;
that alone cannot identify an unknown that lies within that ball.
The query-second measure is equivalent to squared Euclidean
nearest/runner-up ratio, not a local resident-spacing guarantee.

## Actual fresh protocol

* DEV 2039,2053,2063; RESERVE 2069,2081,2083. Independent seeds.
* Width/load 32/32 and 128/64, three populations IID, four equal-density
  clusters (spread .45), and four mixed-density clusters
  (spreads .20/.45/.75/1.0).
* All 1728 native learning events stored through existing write owner.
  Generated query panels, known/unknown from the same population,
  random order. DEV perturbations 0,.35,.7,1.,1.3. HELD additionally
  unseen 1.6. 5400 DEV physical read ticks and 38880 HELD ticks.
* Six identical physical read budgets on each HELD fixture; no
  label-dependent behavior. Locked DEV policy before any HELD acquisition.
* DEV objective: max correct with zero known errors and zero unknown
  admissions, tie break stronger score, absolute gap, geometry floor,
  then lower radial threshold. No HELD selection or tuning.
* Exact DEV checkpoint matches final archive development/calibration
  (uncompressed SHA256 49e5f1748b317ab8e23d03fb24a4e894f73f3dd8edb619cdc5b34b95960db2f0).
* Frozen runtime source SHA256:
  5eb8316176117715c37d7a06c2759adee1c69f503288a0cfa95e0b2d3710a3c5.
  Uncompressed raw archive SHA256:
  56adf5d2bbb48d5ee972dfacf0009a3bc55c1f84d89b5ac5044c147a8577edc2.
* Independent audit replays all 37,953 grid candidates, all physical
  decisions and input/writer/output digests. Independent scores
  computed using NumPy unit vectors and squared chord distances.
  Max score/geometry/radial errors 6.66e−16/2.08e−14/2.49e−13.

## DEV outcome (4320 known,1080 unknown)

| Family | Grid | Feasible | Correct | Selected |
|---|---:|---:|---:|---|
| Raw |81|39|2452|score .7/gap .1|
| Relative |576|406|2458|score .6/gap .1/relative .5|
| Bisector|576|417|2452|score .7/gap .1/bisector .1|
| Radial only|2160|1666|2998|score .5/gap .05/query-second .65|
| Joint |34560|30732|3089|score .5/gap .01/bisector .1/query-second .65|

All chosen DEV candidates have zero errors/unknown admits. Resident
nearest and third radii were not selected; query-second ratio won.
This is meaningful negative evidence for the original local radius
hypothesis, not a reason to cherry-pick alternative thresholds.

## Reserve outcome (5184 known/1296 unknown per arm)

| Mode | Correct | Wrong known | Unknown admit | Known abstain | Cluster / IID / Mixed correct |
|---|---:|---:|---:|---:|---:|---|
| Fixed raw |1479|0|0|3705|13 / 917 / 549|
| Calibrated raw |2580|2|0|2602|691 / 1057 / 832|
| Relative |2623|1|0|2560|711 / 1090 / 822|
| Bisector |2580|2|0|2602|691 / 1057 / 832|
| Radial |3207|2|0|1975|771 / 1525 / 911|
| Joint |3292|2|0|1890|771 / 1525 / 996|

Joint gains 712 (+27.60%) correct vs matched raw; joint vs radial
adds 85 correct, all mixed density. Same two wrong-source decisions
remain in radial/joint as in calibrated raw: IID noise1.6 and mixed
noise1.3. Among the 4320 known/1080 unknown at the shared DEV severities,
calibrated raw2544 and joint3086 correct, both one wrong known and
zero unknown admitted. No general safety claim from finite correlated
panels. No proof that resident-based radial normalizers improve
coverage; the selected query-relative ratio does. No evidence that it
fixes the two intrinsic ambiguous source identities. Default unchanged.

## Next direction

More fixed-score transformations have diminishing value. Independent
actual observations (rather than another score from the same input)
might resolve ambiguities. A future paired physical-view acquisition
should compare equal two/three tick budgets, include single-view
controls, same-source but independent noise, unknown/conflicting and
unavailable observation controls; no injected target or forced output.
Before that, return to a separate promising performance qualification:
closed DHT exact PPR cold/warm crossover including setup/fingerprint
and changing owner costs, not a new unconditional runtime default.

## Verification

20 focused tests, 3691 curated CPU passed (8 skipped, 15 subtests),
1006 NightLab passed. Local Python 3.12.16; an independent historical
CXXXIII Python 3.11 CI audit mismatch was localized during this phase
and handled as a separate narrow CXXXVI portability correction.
