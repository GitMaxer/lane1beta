# GOA-Orange · CSA-05: real device/participant nuisance test

**Status:** detached empirical physical-descriptor test, no HKB
authentication, biometric identification, semantic interpretation or
native organism claim. A critical falsification of the idea that coarse
cross-space correspondence automatically provides useful individual
knowledge across devices.

## Source and split

Weiss (2019), [WISDM Smartphone and Smartwatch Activity and Biometrics
Dataset](https://doi.org/10.24432/C5HK59), UCI (CC BY 4.0).
Official outer SHA `6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469`
and embedded inner SHA
`1cf32e8d3a0ecc101bd299fba22545273dcb7de1c9565e0b7844abdfbc6b1695`.

Reuse existing within-device 20 Hz accel/gyro aligned-window reader with
bounded interpolation and two non-overlapping 10-second windows.
Across the 51 participants and 18 annotated activities obtain **899 of
918** paired participant/activity groups (19 missing). The two windows in
each device are averaged to one source row (3,596 window views total);
they are not independent subjects/evidence. The phone/watch link is a
coarse participant+activity annotation, **not an asserted synchronized
physical time pair**. No assertion of independently authenticated HKB
facts. No prediction of personal identity.

Fixed 12D physical motion descriptor from acceleration and angular-speed
magnitude, energy along/across measured mean gravity proxy and temporal
autocorrelation/spectral centroid. It is invariant to a common orthogonal
sensor-axis transform (test verifies), not inherently invariant to where
on the body a phone/watch is worn. Equal-width 12D raw sensor-axis
mean/std baseline maps to the *same target invariant descriptor*.
The target geometry is a physical measured signature, not semantic truth.

Six deterministic splits: 20 FIT, 15 CAL, 16 HELD participants disjoint
within each split, plus 12 FIT and 6 genuinely held activity contexts.
Repeated splits share the public subjects; aggregate HELD evaluations do
not increase independent participant count. Source/target scaling fixed
from FIT known activities only (one weighted vote per participant).
All ridge regularization selection leaves out whole FIT participants.
CAL of novel activity merely tests applicability; that activity never
enters fitting or hyperparameter selection. Qualified activity map
requires at least 6 independent CAL participants and every CAL row below
fixed normalized-RMS tolerance. Primary 1.5 FIT standard deviations,
with 1.0/2.0 sensitivity in evidence. These are engineering diagnostic
thresholds, not physical-unit error guarantees.

## Equal-width controls

Both directions phone→watch and watch→phone, same source group budget:
global/local mean, identity, global/local rigid, affine ridge, source raw
axis ridge, activity-preserving participant-shuffled ridge (removes
individual pairing), and participant-preserving activity-shuffled ridge
(removes activity correspondence). Context residual ridge learns one
shared affine map on local activity-centered FIT residuals, plus distinct
source/target activity origins. Origins are re-estimated without the
left-out FIT participant on every validation fold. Compare shuffled
residual map with same origins. For held activities no local model is
fit; evaluate global maps only. Standardized target descriptor is the
same for every control within a device direction.

All full affine and rigid maps have equal 1,248 numeric parameter bytes
(12×12+12 FP64), plus a shared 384-byte normalizer interface. Known local
maps nominally store 12 × 1,248 = 14,976 bytes over available contexts;
shared residual map stores its one map plus 12 source/target origin
pairs = **3,552 bytes**, 76.3% lower. A local mean requires only its
effective 12 values per context (1,152 bytes for 12 means), less than
either learned geometric model; the common interface pads it for
comparison. No HKB calls or native runtime.

### Real held participant results (known activity)

Rows give average normalized per-feature RMS error (lower is better),
then 1.5-threshold CAL-qualified correct/served (1,131 total held rows per
direction across six overlapping splits).

| Model | Phone→watch RMS / correct/served | Watch→phone RMS / correct/served |
|---|---:|---:|
| Global mean | .922 / 859/865 | .877 / 770/785 |
| Global ridge | .741 / 775/783 | .643 / 876/892 |
| Global raw-axis ridge | .807 / 780/785 | .722 / 740/755 |
| Global activity-preserving participant-shuffle ridge | .746 / 774/784 | .642 / 840/862 |
| Global participant-preserving activity-shuffle ridge | .942 / 825/833 | .903 / 802/817 |
| Local activity mean | .502 / 1025/1035 | .583 / 974/988 |
| Local activity ridge | .519 / 1045/1052 | .586 / 983/989 |
| Local activity shuffled ridge | .533 / 952/957 | .615 / 921/942 |
| Shared context residual ridge | .509 / 1017/1021 | .584 / 982/990 |
| Shared context shuffled residual ridge | .501 / 1031/1035 | .583 / 976/989 |

Global full-rank rigid refuses every panel; local rigid fits only 2/72
panels in each direction (1/72 CAL-qualified). The strongly redundant,
activity-linked measured geometry is not well described by exclusively
full-rank rigid alignment. This is a useful negative.

Invariant source descriptor improves unconditional global ridge RMS vs
equal-width raw sensor coordinates around 8.2% phone→watch and 10.9%
watch→phone. But **actual individual pairing adds almost no global
advantage** over activity-preserving shuffle. Destroying activity
correspondence worsens prediction even when participant is preserved.
The coarse activity signal dominates cross-device descriptor prediction.
Local mean is a strong, cheaper baseline and unconditional RMS is
slightly better than local ridge. The latter qualifies more held
rows/correct results at the chosen threshold, but not a uniform accuracy
advantage. Shared residual geometry reduces parameter bytes relative to
12 local maps but does not show participant-specific residual benefit
over its shuffled control; the simple mean remains competitive and
cheaper. Do not make it an unconditional default.

### Real held participants *and held activity contexts*

571 held rows per device direction across overlapping splits; each
activity excluded from FIT model/scaling. Same format.

| Model | Phone→watch RMS / correct/served | Watch→phone RMS / correct/served |
|---|---:|---:|
| Global mean | .957 / 361/364 | .934 / 330/333 |
| Global ridge | .886 / 330/332 | .820 / 376/381 |
| Global raw-axis ridge | .910 / 361/364 | .868 / 376/381 |
| Activity-preserving participant-shuffle ridge | .883 / 360/364 | .815 / 394/397 |
| Participant-preserving activity-shuffle ridge | .975 / 360/364 | .967 / 313/317 |
| Identity | .960 / 241/253 | .960 / 241/253 |

Independent novel-context CAL does not establish a matched-pair
advantage: activity-preserving shuffle is slightly stronger on both
directions. The invariant representation gives lower unconditional
normalized RMS than raw-axis baseline, but the selected qualification
threshold can favor other controls. Single-window held errors (included
in JSON) are generally larger than 2-window averaged; don't count more
views as additional truth. No claim of source semantics, new causal law,
or native execution.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.wisdm_interspace --wisdm /path/to/pinned/wisdm-dataset.zip > descriptors.json
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_wisdm_interspace --descriptors descriptors.json
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_wisdm_interspace -v
```

The benchmark can also read the pinned raw archive directly with
`--wisdm`. Complete compressed results include source group/time records,
exact descriptor digest, split identities/activity groups, thresholds,
per-panel errors and memory/timing diagnostics; summary includes
evidence hashes. Raw dataset and descriptor cache are not committed.
Tests exercise common-axis invariance, independent-group weights and
leave-group-out fit, context-origin fit without leakage, shuffle
marginals and independent CAL group/threshold guard. The next plausible
research question is whether explicitly rank-limited geometry preserves
quality at lower map memory in these redundant sources, not whether
higher-dimensional slots can replace actual evidence.
