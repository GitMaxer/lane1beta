# CAM Phase CXLII — physical observation diversity and EC phase geometry

**Status: detached native Hippocampus experiment; not admitted.**
Parent research commit `b8e552c16c3a570e45b8fbbda165ff132dededbb`.
No active Flat/CA3 policy, default behavior, main merge, language completion,
G3 qualification, or CUDA/6 GB claim. Inputs are synthetic continuous families
with explicit training geometry; this is not evidence of semantic invariance.

## Research rationale and hypothesis

- [Chen, Dobriban & Lee, A Group-Theoretic Framework for Data Augmentation, NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/hash/f4573fc71c731d5c362f0d7860945b88-Abstract.html):
  augmentation can reduce variance when transformations preserve relevant
  structure; arbitrary perturbations need not be invariant.
- [Complementary learning systems within the hippocampus (2016)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5124075/):
  fast episodic separation and extraction of common structure can conflict.
- [Event Integration and Temporal Differentiation](https://pmc.ncbi.nlm.nih.gov/articles/PMC10919070/):
  CA3 overlap can grow for related experiences, without requiring identical
  representations for distinct events.
- [Experience-dependent hippocampal pattern differentiation prevents interference during subsequent learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC4820837/):
  representational differentiation is an alternative to indiscriminate overlap.

These motivate an empirical test, not a transfer of human measurements into
a model. Ziwago's actual EC is a periodic cosine projection, followed by
sparse DG and CA3. Raw perturbation energy does not bound phase displacement.
Native recurrent Hebbian learning also decays all weights above its capacity;
presenting four distinct observations can consume the same number of physical
ticks as four identical observations while adding more distinct engrams.

## A. Fixed physical acquisition comparison

Eight DEV fixtures total (seeds 2309,2311) and twelve held fixtures
(seeds 2333,2339,2341; each seed two geometries: EC 32/new 8, EC 128/new 16;
each independently iid or four-cluster inputs). CA3/DG width 128, capacity 17.
Eight old families and the new cohort first undergo one clean physical
observation apiece. All arms branch from that exact native learned state,
then consume four shuffled rounds of the new cohort, followed by eight
identical unrelated distractor observations. All arms get 56 or 96 actual
training ticks, identical rounds and distractor order. No native labels are
given to `step`, no forced mapping or synthetic target writes, no inferred
episode edges. Each independent write uses the existing native-same-delta
receipt scope and resets sequence state (no fabricated chronology).
All reads are cloned, read-only native ticks; no extra training is done
during a read. No DHT episode materialization is added in these fixtures.

Four modes: identical clean repeat; one noisy variant repeated; four
independent normalized perturbations; two opposite perturbation pairs.
Nonclean exposure RMS is 0.2 (matched energy); the antithetic raw mean
perturbation is zero. Held observations use independent randomness and raw
RMS 0, .1, .2, .4, .7, two observations per family per level (known clean
inputs repeat intentionally). Eight never-trained novel families also tested.
The first actual clean writer is the frozen CA3 identity reference; first
actual concept-cell winner is the concept reference (shared owners cause
abstention, not credit). Native completed CA3 bits and raw DG→CA3 bipolar
bits are compared to reference codes by exact Hamming overlap, with unique
top required; concept score is the actual winner, compared to the frozen
identity. These are detached diagnostics, not native rejection policies.

One common guard per channel was locked on DEV before held acquisition:
CA3 overlap >=112/128, runner-up gap >=24; concept cosine-like native score
>=.65, gap >=.05. DEV: just 2 safe CA3 and 128 safe concept decisions across
12800 known and 5120 novel per channel. Unknown in the table means a never-
trained family mapped to a known reference, not a native production refusal.

Held retention after distractors (old 960, new 1440, novel 960 per mode):

| Training | CA3 old / new unique correct | CA3 new bit accuracy | Concept new correct | Guarded concept new |
|---|---:|---:|---:|---:|
| clean repeat | 89 / 32 | 33.39% | 393 | 115 |
| noisy repeat | 33 / 71 | 37.25% | 306 | 0 |
| independent | 18 / 62 | 35.72% | 302 | 0 |
| antithetic | 30 / 62 | 35.46% | 296 | 0 |

All guarded CA3 retention decisions abstained, including known cases.
Clean post-acquisition CA3 also admitted **one wrong** known answer at the
locked gate (4 correct new). No claim of safe readout. Unguarded CA3 new
wrong at retention: 1390,1193,900,1112 respectively; novel mapped to known:
947,826,640,746. A lower wrong count can reflect more ties. The raw reference
read retained 258/960 old and 402/1440 new regardless of mode, showing that
the fixed pre-recurrent path did not improve. On all three held seeds,
independent raw variation harmed old exact CA3 relative to clean repeats.
Mean within-family writer Hamming distance from clean: 0,.4365,.4352,.4340;
mean distinct codes in four exposures: 1,1,4,4. Zero average raw
perturbation did **not** prevent native code fragmentation.

## B. Fresh phase-geometry intervention

Following A's negative result, a separate fixed experiment on **new**
seeds 2371,2377,2383 (12 fixtures, same geometries) uses norm-preserving
geodesic training observations. No additional tuning on A held or B held;
same prior DEV threshold, no selection over B evaluation scores.

For observed center x, radius R=||x||, input dimension d, target Euclidean
distance l=.2 sqrt(d), u=x/R, set c=1-l²/(2R²), s=sqrt(1-c²), and
y=R(cu+sv), v perpendicular to u and ||v||=1. Hence ||y||=R and
||y-x||=l, preserving native input RMS up to FP32 rounding. A is the actual
linear unwrapped grid phase map diag(grid_freq) times w_in_ec, acting on
RMS-normalized input. B is an orthonormal basis for x-perp; its restricted
phase map A B has SVD U S Vᵀ. The low-phase intervention samples projected
random directions in B times the lowest quartile of right singular vectors
(minimum two). Norm and raw RMS are matched across the sphere controls.
Antithetic geodesics use v and -v; pair tangential drift cancels (radial
geodesic curvature remains). The encoder weights and source centers are
known before scheduling, not chosen from held outputs. Additional offline
SVD/geometry computations are not free runtime performance, but no
additional physical ticks are consumed. No live owner is modified.

| Mode | Mean actual phase RMS | Mean actual EC cosine | Mean writer Hamming distance |
|---|---:|---:|---:|
| clean repeat | 0 | 1 | 0 |
| sphere independent | 2.8893 | .1568 | .4307 |
| sphere antithetic | 2.8726 | .1564 | .4342 |
| low-phase independent | .5531 | .8499 | .2564 |
| low-phase antithetic | .5516 | .8505 | .2481 |

The independent matching reduces mean phase RMS by ~80.9% and writer
Hamming change by ~40.5%, retaining on average 3.125 distinct codes per
four exposures (unrestricted sphere 3.9792). Low-phase antithetic retains
3.0521. This is measured in actual native EC and writer receipts, **not**
in a surrogate continuous model.

Held retention (same denominators as A, disjoint owners):

| Training | CA3 old / new unique correct | Concept new correct | Guarded concept new |
|---|---:|---:|---:|
| clean repeat | 70 / 22 | 364 | 109 |
| sphere independent | 40 / 60 | 299 | 1 |
| sphere antithetic | 40 / 60 | 306 | 0 |
| low-phase independent | 66 / 50 | 353 | 48 |
| low-phase antithetic | 67 / 32 | 355 | 55 |

Low-phase methods recover much of the old CA3/reference concept retention
relative to equally energetic unrestricted sphere variants, but not
unambiguously relative to clean repeat; concept new recognition improves
against the corresponding sphere control on each of the three held seeds.
At the locked concept gate low-phase independent and antithetic each admit
one wrong old observation at retention (zero novel admissions); clean also
admits one wrong old. Unguarded CA3 wrong new: 943,1142,1150,1328,1223.
All modes have zero guarded CA3 retention successes. Low-phase independent
post-acquisition CA3 produces two correct and two wrong decisions under
the locked gate. The collapse in CA3 bit accuracy (33–37%) is not fixed.
No safe activation or free-generation proof. Metric headline is **phase
stability and relative preservation**, not improved autonomous knowledge.

## Verification and reproducibility

- 8,480 actual native training ticks (A 4,880, B 3,600), 87,360 actual
  native read ticks (A 50,400, B 36,960) across 8 unique seeds, 32 fixtures
  counting DEV. Shared initial training and baseline reads counted once.
- Independent audit replays every individual native CA3 Hebbian increment
  after exact capacity decay, verifies each typed SHA against actual
  receipts, reconstructs exact bit ranks with Python integer Hamming
  distances, recomputes concept winner/gap, thresholds, training geometry
  and budget. B additionally independently reconstructs the tangent basis
  and low singular subspace, verifies supported realized directions,
  opposite-pair tangency, equal norm and actual EC cosine.
- Two full-fixture unscoped native controls replayed 2,096 + 2,616 ticks
  with exact CA3 output and native concept winners. No assertion about
  full organism state outside explicit learned-owner SHA coverage.
- 10 focused tests pass. Full curated CPU and NightLab and exact GitHub CI
  are separate post-publication qualifications.
- Runtime source SHA: `9189abc4ba76bbd745c9b73412e47dd3f41332bf7fca74262f9b844673fbe474`.
- DEV archive SHA256 `1c051b6546f190b21187683875da4130d8a5374c19f1cc81d6db44d6de1f05e7`;
  A held `298f8566f8a396733d1dd40c09e842af2440e26c1cfd6a651e4fb4018a1784fb`;
  B held `2ea509adf55ac19b76f2682f76e7504a6db231a4dd64f0cf5c360dc0703d13c4`.
  Join ordered B gzip parts before verifying hash or reading. Files retain
  exact actual writer codes and all held native outputs, not just counters.

Run with CPU, one Torch/BLAS thread, from repository root:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python tools/probes/cam_observation_curriculum_probe.py --dev /tmp/142-dev.gz --out /tmp/142-held.gz
python tools/probes/cam_observation_curriculum_audit.py --dev /tmp/142-dev.gz --held /tmp/142-held.gz --out /tmp/142-audit.json
python tools/probes/cam_observation_phase_geometry_probe.py --prior-dev /tmp/142-dev.gz --out /tmp/142-phase.gz
python tools/probes/cam_observation_phase_geometry_audit.py --prior-dev /tmp/142-dev.gz --raw /tmp/142-phase.gz --out /tmp/142-phase-audit.json
python -m pytest -q tests/test_cam_observation_curriculum.py
```

**Next hypothesis:** separate invariance of a conceptual family from distinct
episodic storage; test capacity-aware redundancy/novelty dosing of the actual
CA3 writer under exactly the same observations and budget, with old identity
protection and independent held queries. Merely adding more presentations
or widening an unconstrained perturbation is not supported by this phase.
