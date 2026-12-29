# CAM CXLIII — actual CA3 redundancy-dose learning

**Research only; default-off; no semantic admission.** Parent
`d87d81fdcccc3fd90854af57244434f27f22efdf` (CXLII). Native CA3 auto writer,
not Flat free-language qualification. Main not modified.

## Motivation and rule

The CXLII phase-aware acquisition reduced EC phase displacement, but did not
resolve old-vs-new CA3 retention. [Frémaux & Gerstner, three-factor learning
rules (2016)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4717313/) discusses
novelty-modulated plasticity to limit overwriting. [Benna & Fusi, complex
synapses (2016)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4697483/) motivates
different storage/forgetting timescales; [Selective consolidation via
recall-gated plasticity](https://pmc.ncbi.nlm.nih.gov/articles/PMC11257680/)
motivates testing actual stability rather than only incoming similarity.
These do not establish that the specific rule below works.

For actual bipolar writer code x (length N), the native increment
D(x)=(xxᵀ-I)/N. The exact normalized Frobenius overlap of two off-diagonal
increments is ((x·y)²-N)/(N(N-1)). Let d=1-max(0,max_j overlap(D(x),D(x_j)))
over *preceding actual informative observations*. Hamming bit counts compute
the integer dot; equal or opposite bipolar codes have equal increments,
therefore d=0. This is **write redundancy**, not identity or meaning.
No family label, future observation, held answer, or external confidence
enters this rule. Ledger bounded by 128 sources in a fresh explicit
disposable owner, no durable state or checkpoint addition, no stacking
with alternate auto-associative writers.

Native decay factor b=C/(C+1) after native informative-event count reaches
capacity C, otherwise b=1. The experimental coupled update is
W<-clip(b^d W+d D(x),-1,1). d=0 suppresses both forgetting and the proposed
write; d=1 reproduces the native rule exactly. Actual physical learning
event count still increments, including zero-dose events. Distinguish
event count from nonzero matrix changes and effective delta mass. The
computation adds bounded history comparisons, not demonstrated latency
or memory savings. Two explicit ablations apply dose to only delta or
only decay. No such dosing is active outside the scope.

## Prespecified native experiment

Five fresh seeds (2393,2399,2411,2417,2423), two widths (EC32/new8,
EC128/new16), iid and four-cluster inputs, 20 fixtures. DG/CA3=128 native
capacity 17. First eight old and n new families have common first clean
native writes. Four shuffled learning rounds then alternate two exact
clean repeats with two independently generated CXLII low-phase geodesic
variants for each new family. Subsequently eight identical distractor
observations are physically learned with full native dose in **all**
arms. Thus all arms have 56/96 actual learning ticks and same actual
input order and pre-recurrent CA3 writer codes. This tests redundancy
in a mixed-view regime, not all forms of experience.

Six arms: native unchanged; adaptive novelty; uniform matched effective
delta and logarithmic decay masses from adaptive receipt history;
shuffled dose sequence preserving exact masses; delta-only; decay-only.
Uniform and shuffled are retrospective yoked controls, not proposed online
policies. Yoking per before-/after-native-capacity band avoids changing the
aggregate logarithmic decay simply by moving dose before the capacity
threshold. No held outcomes are used to choose doses. All six share
actual post and distractor retention read panels, fixed independently
perturbed raw observations at RMS 0,.1,.2,.4,.7, two per family per level;
eight novel never-learned families. Exact Hamming rank (unique top only)
against common first native writer references is a detached diagnostic,
not a native source-rejection decision. The concept-cell identities are
first native winners, with shared owners abstaining. CXLII DEV thresholds
are loaded unchanged before evaluation (CA3 >=112/128 gap >=24; concept
>=.65 gap >=.05). No retuning.

## Actual receipts, effective write dose and held results

| Arm | Active physical events | Nonzero delta | Matrix changes | Delta mass | Decay log mass / log(b) |
|---|---:|---:|---:|---:|---:|
| Native | 960 | 960 | 960 | 960 | 950 |
| Adaptive | 960 | 353 | 353 | 297.4998 | 297.4998 |
| Uniform | 960 | 950 | 950 | 297.4998 | 297.4998 |
| Shuffled | 960 | 353 | 353 | 297.4998 | 297.4998 |
| Delta-only | 960 | 353 | 950 | 297.4998 | 950 |
| Decay-only | 960 | 960 | 960 | 960 | 297.4998 |

Adaptive: 607/960 exact zero-delta AND zero-decay events leave the actual
CA3 matrix bitwise unchanged (63.23% fewer nonzero deltas), effective
delta mass -69.01%. This is neither fewer physical observations nor a
whole-network speedup. Mass equality is independently verified per fixture.

After distractor learning, denominators old 1600, new 2400, novel 1600
per arm:

| Arm | Old unique correct | New unique correct | Old/New bit accuracy | CA3 known wrong | Novel mapped to known |
|---|---:|---:|---:|---:|---:|
| Native | 106 | 83 | 36.71% / 34.41% | 1355 / 2104 | 1458 |
| Adaptive | 40 | 140 | 35.42% / 35.15% | 1391 / 2012 | 1434 |
| Uniform | 71 | 81 | 35.79% / 34.24% | 1158 / 1826 | 1233 |
| Shuffled | 54 | 118 | 35.80% / 34.42% | 1319 / 2048 | 1371 |
| Delta-only | 89 | 78 | 37.69% / 37.09% | 1268 / 1919 | 1357 |
| Decay-only | 111 | 74 | 36.53% / 33.48% | 1313 / 2070 | 1435 |

Adaptive new exact recognition grows by 57 vs native but old drops by 66
(all five seeds have worse old), and total 180 vs 189. Against same-mass
uniform and shuffled, adaptive improves new but lowers old. Delta-only
raises bit accuracy but not top identity; decay-only marginal old gain
with new losses. No simultaneously improved safe native pattern completion.
All adaptive strict CA3 retention observations abstain; the native and
shuffled each admit one correct new (zero wrong/novel), decay-only admits
one wrong new, other modes abstain. Native post has four correct and two
wrong new; shuffled post ten correct and four wrong. Concept retention
is numerically identical in all arms (312/1600 old, 578/2400 new
unguarded; 96 safe gated new, zero gated old). Raw writer-rank outputs
are exact across paired arms. Do not equate any diagnostic with language
or semantic generalization.

**Decision:** retain default native behavior. A familiar increment can be
insufficiently supported by the current recurrent weights, and an
unfamiliar increment may be unnecessary or destructive. Next investigate
pre-write **actual recurrent field deficit** rather than novelty alone,
using the same budget, yokes, old-identity/no-regression and independent
held readout. Novelty suppression is not an admission criterion.

## Reproducibility

- 9,120 actual training ticks and 72,800 actual read ticks, including
  baseline once per fixture. Six arms x 20 owners.
- Independent audit reconstructed every matrix from native bipolar
  observations and actual dose, bitwise checked before/decayed/delta/after
  SHA, exact rank-one overlap from integer vector dot, yokes, input/tick
  identity, output hash, held rankings and counters.
- Native unscoped replay matched 536 ticks. Exact pre-change parent
  `ca3_store` method replayed on all five seed owners, 1480 paired ticks,
  with identical learned-owner fingerprints, CA3 outputs and concept
  winners. This is scoped CPU control, not full G3. Focused test set 11/11
  passed (new dose and existing native/alternate writer tests).
- Runtime source SHA `d7f06cd20fca105e6080d2ac11360e157a42b2fb1b2c310ba9d8a433f58db4f6`.
  Parent Hippocampus source SHA `6f8de83e7fdd338bee9dad2cd7c189a52dd8b2a734ead281d074109bef9d4c7c`.
  Prior CXLII DEV SHA `1c051b6546f190b21187683875da4130d8a5374c19f1cc81d6db44d6de1f05e7`.
  Native receipt archive SHA `6567632d76cbcb3e4142a4f5cc07d608ed18657224e73f77df89688c7bd36fb1`
  (join ordered gzip parts). Full CPU/NightLab and GitHub CI separate.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python tools/probes/cam_ca3_dose_probe.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --out /tmp/143-held.gz
python tools/probes/cam_ca3_dose_audit.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --raw /tmp/143-held.gz --out /tmp/143-audit.json
python -m pytest -q tests/test_cam_ca3_dose.py tests/test_cam_ca3_auto_writer.py tests/test_cam_ca3_information.py tests/test_cam_ca3_subspace.py
```
