# CAM Phase CXXXIX — two actual sensory observations

**Status:** detached default-off experimental read mode. No source
injection, no early forced answer, no native live/G3/CUDA/release
claim. Explicit caller observation boundary does not identify target.

## Localization and research

CXXXV's same-view radial/angular combination gained coverage but
retained two wrong-source decisions; it cannot change the strict
raw winner. Test whether a genuinely new physical observation
has new information rather than another transformation of the
same vector. [Dong et al., Multi-View Feature Engineering and
Learning, CVPR 2015](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Dong_Multi-View_Feature_Engineering_2015_CVPR_paper.html)
and [Su et al., Multi-View CNNs, ICCV 2015](https://www.cv-foundation.org/openaccess/content_iccv_2015/html/Su_Multi-View_Convolutional_Neural_ICCV_2015_paper.html)
motivate extra actual observations. [Wald, Sequential Tests,
1945](https://doi.org/10.1214/aoms/1177731118) motivates evidence
accumulation with explicit observation cost. This is not a CNN
or an SPRT, nor is independence inferred from time adjacency.

## Mechanism

An explicit non-nested pair group within the bounded read scope
allows up to two consecutive actual physical steps. The first
observation never admits a source. The second uses actual read
input scores and the stored first input witness from this group.
Invalid, stale or incomplete groups cannot leak first evidence
into another pair. Third tick rejected before execution. Existing
exact chosen-source address, row and input digest checks apply.
No learned owner change or default hook activation.

For unit-input cosine scores s1_i,s2_i from the exact raw anchor
bank, pooled score m_i = (s1_i+s2_i)/2. Rank all actual sources.
Apply absolute score/gap, pooled bisector and query-second ratio
(1−m_i)/(1−m_runner-up). It is a mean squared unit-chord distance
ratio, not a posterior. Check actual view agreement q1hat·q2hat
and minimum individual score of the pooled top. Consensus also
requires both individual winners agree with pooled winner.
Baselines first-only and second-only use the same strong
single-view radial+bisector decision, but both wait until the
actual second physical step and keep the same two-tick budget.
All modes abstain from early admission.

## Fresh physical protocol and evidence

* DEV 2153,2159; RESERVE 2161,2179,2183. Width/load32/32 and
  128/64, IID, four-cluster, and mixed-density sources.
* 1440 actual native learning ticks; 8640 DEV and 96768 HELD read
  ticks. For independent same-source views use separately drawn
  noise; unknown inputs share their unknown source identity.
  Explicit conflicting pairs include differing known sources of
  same cluster and unknown+known. Neither label nor intended
  conflict passed to policy.
* DEV noise0,.35,.7,1.,1.3; HELD extra1.6. Prespecified same-budget
  repeated actual input and correlated (.9 common noise) controls
  at .7,1.3, same first observation as independent condition;
  coherent known/unknown only for these controls.
* Two additional singleton groups (eight separate native writer
  receipts) withheld second views; both abstained, no synthesized
  second observation. Tests also cover stale rival, invalid second,
  group exhaustion and conflicting clean sources.
* DEV calibrate max correct with zero known errors and zero unknown
  admissions, plus zero conflict admissions for both pair methods.
  Single-view baselines fitted on coherent panels and explicitly
  assessed on conflicts (they have no pair consistency criterion).
  Locked all models before reserve. No reserve selection.
* Frozen runtime source SHA256
  cfe41e4e9fddbc84d087eec27f4e41ba469333f027e42c117f7189568ddc0bbb.
  Exact DEV checkpoint matches final DEV and calibration, uncompressed
  SHA256 b79a05fef8038f4b439246a596296cd8c53359c279202a528efe77ff4361f466.
  Uncompressed raw archive SHA256
  447adb3860bb441c779ca594a8fccacf626cfd457132d47598184f3b3746ab0c.
* All actual input score/geometry/witness ranks match across arms;
  store shared actual pair witness once and individually packed
  exact binary output receipts/digests for each physical step.
  Independent audit verifies all score vectors, geometry, radial,
  pair agreement, exact output reconstruction and grid decisions.
  Max errors 6.25e−16/3.76e−14/5.52e−13/8.88e−16 respectively.
  The gzip stream is split into sequential part00/01/02 (24 MiB
  max per tracked file) without changing one byte of the stream.
  Reassemble by cat part00 part01 part02 > raw.json.gz, then run
  tools/probes/cam_sensory_pair_audit.py raw.json.gz --out audit.json.
  Test reconstructs and verifies original uncompressed SHA.

## DEV selection (2880 known,720 unknown,720 conflict)

| Mode | Grid | Feasible | Correct | Wrong/unknown | Conflict admitted |
|---|---:|---:|---:|---:|---:|
|First only|600|447|1939|0/0|213|
|Second only|600|417|1893|0/0|475|
|Mean|14400|8112|1655|0/0|0|
|Consensus|14400|9768|1862|0/0|0|

First/second both score .5, gap .1, bisector .1, ratio .65.
Mean score .6, gap .05, bisector .2, ratio .5, agreement .2,
view-floor .6. Consensus same but ratio .8. All 30,000 grid
choices independently replayed.

## Actual independent reserve (5184 known/1296 unknown/1296 conflict each)

| Mode | Correct | Wrong known | Unknown admitted | Conflict admitted | Known abstain |
|---|---:|---:|---:|---:|---:|
|First only|3075|0|3|358|2109|
|Second only|3111|0|3|759|2073|
|Mean|2484|0|0|2|2700|
|Consensus|2862|0|0|2|2322|

Both pair mechanisms reduce false conflicts dramatically (consensus
759→2 vs second-only, −99.74%) and unknown admissions 3→0, but
not zero conflict, and consensus loses 249 correct vs second-only
(−8.0%). Both conflict errors occur at cluster .35 and mixed
clean, not only severe shift. Do not claim safe activation.

| .7/1.3 matched coherent (1728 known,432 unknown) | First only correct | Second only | Mean | Consensus |
|---|---:|---:|---:|---:|
|Independent|910|934|572|810|
|Repeated|910|910|601|803|
|Correlated .9|910|929|594|793|

All known wrong counts zero. One unknown admitted by consensus
under correlated cluster 1.3; all other listed controls zero.
Repeated input is not independent evidence. At these severities
mean policy's matched repeated count even exceeds independent;
does not demonstrate guaranteed benefit.

## Did actual new information recover a wrong raw top?

Across coherent known independent pairs, first raw top wrong
329 times. Second actual view puts true source first 207/329,
same wrong top just 10/329. Pooled raw rank puts true top 215/329.
But conservative calibrated output admits **zero** of those
recoveries. All first-only wrong candidates already abstained;
consensus cannot mathematically correct disagreeing top labels.
This is meaningful localized negative evidence: the signal exists,
the safety guard/representation confidence cannot use it yet.

## Next decision

A proper conflict alternative can compare same-source joint
reconstruction with distinct-source reconstruction, use actual raw
Euclidean (not only direction) and an independent two-view noise
estimate from the difference. Preserve both unknown and conflict
controls; target-blind generalized likelihood diagnostic, no
distribution-free guarantee. Fresh DEV and reserve to investigate
the signal currently lost during safety gating; no retrospective
tuning, no live/default policy change.

## Verification

15 focused tests, 3709 curated CPU tests (8 skipped, 15 subtests)
and 1006 NightLab passed. No native default change.
