# CSA49 — Budgeted sequential source chart acquisition

**Research candidate, not a runtime default.** Explicit two candidate source
charts A/B, withheld chart Y. Start with current A, predict benefit of reading
B using A alone, request only selected B, never infer missing B or read the
query target. Full-coordinate learned forecast is not an observed HKB target;
all predicted target coordinates remain epistemically unknown until observed.

## Protocol
Actual synchronized MHEALTH (UCI 10.24432/C5TW22) three accelerometer
descriptors, 480 windows; PAMAP2 (UCI 10.24432/C5NW2H) pinned prior exact
accelerometer extraction, 256 complete windows, no ECG/HR/gyro/demographics.
PAMAP2 source descriptor SHA and official archive SHA checked; previous CSA29
extractor validates exact same-row timestamps and finite raw windows. Two
sensor views of one actual actor/window remain dependent, not additional
witnesses. Fresh fixed six seeds each, all six ordered choices of first/second
and third target role. Actors FIT/CAL/HELD disjoint (5/3/2 and 4/2/2); both
FIT/CAL omit whole held activities. Only exact explicit observed paired rows.
HELD A NPZ, B and Y independent binaries. B selected exact offsets, Y opened
only after committed selection and forecasts. SHA audit of complete B/Y
files occurs post-prediction (not free serving access). Raw datasets omitted
from Git; source manifests and compressed results retained.

FIT-only nested group CV ridge on A, B and [A,B], separate strong full affine
and FIT-selected weighted fusion. OOF per-row squared error reduction from
first to both trains fixed regularized gain predictor on standardized first
source coordinates. Compare simple source norm, fixed CAL upper half threshold
with whole CAL actor representation and >=5% CAL mixed-forecast gain over
first; failure means no B access. A hard integer floor(n/2) cap applied to
descending first-only score (canonical identity tie break) before second
source access. Uncapped fixed CAL threshold retained as diagnostic, hard cap
specified by acquisition contract not selected against HELD. Random control
receives exactly the same second-row count per actor and known/omitted
activity scope (stratification only for diagnostic evaluation, not available
to acquisition model). Unselected output exact equality to first-only. A/CAL
group weighting, target scale FIT only. 72 role/split panels, 1,440 summary
rows, 57,600 repeated arm predictions; 72/72 replay commitments exact.

## Outcome
Mean panel RMS, known / omitted activity (full observed target audit only):
| Method | MHEALTH | PAMAP2 |
|---|---:|---:|
| first-only | .4561 / .9680 | .6155 / .6589 |
| always joint | .3788 / 1.0350 | .5700 / .6127 |
| always FIT-fusion | .3967 / .9182 | .5707 / .6063 |
| gain cap | .4061 / 1.0217 | .5794 / .6363 |
| gain equal-read random | .4228 / .9981 | .5952 / .6400 |
| norm cap | .4433 / .9585 | .5976 / .6358 |
| norm equal-read random | .4334 / .9765 | .5995 / .6419 |

Gain gate activates 35/36 MHEALTH and 21/36 PAMAP2 on CAL, norm 22/36 and
20/36. Capped gain average per-scope secondary reads MHEALTH 44.1% known /
47.0% omitted, PAMAP2 26.9% / 27.5%. Norm 26.1/31.8% and 24.9/27.4%.
Known-context gain is useful numerical operating point for individually
expensive chart reads, but larger-than-single false forecast loss on
MHEALTH new context is decisive negative against default. Always-both
fusion is strongest omitted-context arm; strong first often wins.
Uncapped gain known .4027/.5787, omitted1.0220/.6361; cap does not reverse
conclusion. No extrapolation guarantee from independent CAL.

Retained numerical family 2512 bytes including all direct/fusion controls,
score/normalizer/target scale; single576, joint1088, fusion1160. Conditional
model must retain extra first and joint, not claim lower model memory.
Actual source sparse bytes: capped gain mean B rows43.22/17.39 (2766/1113B)
vs full96/64 rows (6144/4096B); first full A observed and charged for every
conditional method. Equal-read random exact same budget. Sparse file
reads43.22/17.39 vs efficient contiguous always-both B one call, conditional
median .172/.153ms vs efficient full .122/.189ms (shared CPU; no universal
latency win). All model fitting and rejected gate computations charged.
Second-only is a counterfactual standalone one-source control; A file
loaded in shared benchmark, standalone logical read budget does not claim
that actual shared harness saved its read. Raw file SHA audit separately
consumes full B after locked decisions. No native network/energy claim.

## Actual HKB boundary
Strict current exact three FIT/CAL region scope and matching identities,
typed role/time, independent caller/actual source components. Refits model
and gate on current support every invocation, exact frame association
comparison, no offline authority. First query uses A actual receipt, then
source-only gate and hard cap before parsing B payload. Only selected B
queries extracted; unavailable/malformed/mismatched selected observation
refuses that row, no guessed substitutes or retry. Unselected output depends
only on A query and exact model-support receipts, not on held B. First-only
CAL separately must improve >=5% over training mean; selected both CAL
also improves over mean on admitted subset. Individual sources remain
separate. HKB result carries numeric forecast, query source roles/pins and
support/model/decision digest, not a target observation.

Controlled actual HKB 6 seeds × complementary/redundant × gain/norm =
24 arms, all 288 forecast rows served; 24/24 exact detached cold parity.
Scalar result vs full-read batched mathematical control max 2.78e-17.
19 active gates, cap6/12. Complementary mean 3.42 B reads (123.42 total
including 108 current support +12 A), full 132; bytes173.7k vs185.9k;
forecast RMS .0251 vs first .0315 and full .00061. Redundant mean3.83 B
reads,123.83 vs132 total,174.3k vs185.9k, RMS .00131 vs .00150 and .00081.
Conditional observed median CPU 464.5/428.5ms vs full324.8/324.1ms
(complete current refit and receipt qualification included; no default,
source read count savings not latency). Fixture setup separately charged,
actual held target read only after forecasts for error audit. Six focused
tests: hard cap before B parse, exact cold, unselected B revision bitwise
unaffected, equal-value selected B revision changes own receipt only, missing
selected refuses only own row, malformed B no retry, support revision stale,
actual group alias and foreign owner refused. No graph/native/core/HKB write.
