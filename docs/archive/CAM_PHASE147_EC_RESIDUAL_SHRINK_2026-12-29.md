# CAM CXLVII — protected raw residual attenuation in native EC

**Detached native Hippocampus study; not admitted.** Parent research
`733bcbf7f130a5b44275a11c211c599912367eff`. No default/live hook,
main merge, G3, CUDA, or language claim.

## Rationale and mathematical mechanism

CXLVI protected exact EC→DG scores but only slightly improved held
recognition and exposed insensitivity of recurrent CA3 to changed
DG patterns. [Fisher discriminant analysis](https://proceedings.mlr.press/v162/bartan22a.html)
motivates reducing within-family variation while preserving between-family
distinction. [Phase noise in grid-cell models](https://pmc.ncbi.nlm.nih.gov/articles/PMC4004810/)
and [entorhinal circuit variability](https://pmc.ncbi.nlm.nih.gov/articles/PMC8266216/)
motivate examining periodic input geometry. These papers do not validate
this project's exact transformation, which is not presented as biological
equivalence.

Native grid phase is linear in RMS-normalized input u=x/RMS(x),
then elementwise grid frequency, phase and cosine. Protect initial
actual normalized clean inputs X, with rank-r span Q, complement
B. For physically acquired TRAIN variants z of canonical x_i,
form residual R=(z−x_i)B. Choose first min(16, floor(dim(B)/2), rank(R))
right singular directions, map U=B V_top, then
W'_in_ec = W_in_ec (I−λ U Uᵀ), λ=.75. The *entire* prefix span is
protected, including new first clean observations; W'u=Wu for every
u in span(X) in exact arithmetic. Actual FP32 prefix checks: pre-cosine
projection drift <=2e-5, actual EC cosine-vector max absolute drift
<=1e-4, and exact original DG mask. If any fails, retain original W.
This is training-only low-rank attenuation, not a live input filter
or extra neural network. Prefix and TRAIN variants are actual native
observations; fitting cannot access held data. Native weights are
applied to explicit disposable clones only after physical acquisition.
Additional offline projections and SVD are actual computation; no
runtime speedup claimed, no equal total synaptic-update claim.

Five predeclared arms:
- native fixed encoder;
- learned residual top singular directions;
- random orthonormal directions of same rank in the same complement;
- isotropic complement λ'=λ sqrt(k/dim(B)), equal transform
  Frobenius displacement (not necessarily exact native W displacement);
- full complement with λ=.75, larger allowed displacement.

The last arm isolates the case where preserving the clean manifold but
attenuating all its orthogonal directions generalizes better than
finite-sample nuisance-direction estimation. No held threshold tuning.

## Physical TRAIN and independent read experiment

Five fresh seeds 2579,2591,2593,2609,2617; EC32/new8 and EC128/new16;
iid/cluster, 20 fixtures, native DG/CA3 128, capacity17. Common
physical prefix contains eight old and n new source observations.
Shared independent TRAIN-only acquisition of four shuffled rounds of
new raw variants, two RMS=.1 and two RMS=.2, verified against native
writer/input receipt. Fit uses actual prefix plus these TRAIN variants.
All arms then physically present the same variant and eight distractor
observations from the exact prefix snapshot. No held labels supplied
to the encoder or native read. Common prefix and shared acquisition
charged once rather than hidden in arm budgets. Old1600/new2400/novel1600
per arm/stage, independent held raw noise levels 0,.1,.2,.4,.7.
Noise0 repeats the clean source intentionally.

All learned/controlled transforms accepted in **20/20** fixtures,
all 400 clean prefix DG masks exact, maximum actual grid output
drift across modes 2.10e-5; full complement pre-cosine drift
3.36e-7, actual EC drift1.70e-5. Native matrix update norm measured.
Observed TRAIN residual-energy ratios vs native:
learned .40255, random .82923, isotropic .47617, full .0625.
Total native W Frobenius change across 20 independent owners:
229.73/228.42/228.16/515.03 respectively. Full more than twice norm
of the rank-matched controls; do not claim matched parameter-movement
advantage.

### Held retention after distractors

Unique best EC cosine and DG winner overlap are detached diagnostic
identity comparisons to actual clean native observations. Raw/CA3
Hamming ranks use their actual observed canonical writer code. EC
diagnostic gate predeclared cosine>=.9, gap>=.1; DG exact two-winner
unique top, recurrent CA3 gate previous CXLII 112/128 gap24.

| Arm | Old/new unique EC | Old/new strict EC | Old/new strict DG | Old/new raw CA3 identity | Old/new recurrent CA3 identity |
|---|---:|---:|---:|---:|---:|
| Native | 815 / 1159 | 320 / 482 | 330 / 493 | 455 / 657 | 70 / 90 |
| Learned | 861 / 1217 | 327 / 486 | 332 / 495 | 470 / 687 | 70 / 117 |
| Random | 857 / 1198 | 325 / 491 | 329 / 497 | 471 / 681 | 44 / 93 |
| Isotropic | 914 / 1286 | 337 / 498 | 341 / 505 | 508 / 716 | 98 / 66 |
| Full complement | 1043 / 1551 | 350 / 517 | 362 / 523 | 562 / 804 | 57 / 94 |

Full mean actual EC cosine old/new .4774/.4626 vs native .3620/.3315.
Full unique EC new improves on all five seeds (320/311/300/308/312
vs238/242/225/225/229). By held noise levels, new native
480/465/153/33/28 → full480/480/448/106/37. This is a particularly
substantial transfer at raw RMS .2 on independent directions, not
just repetition. Full held strict DG new 478/41/4/0/0 vs
478/12/3/0/0; absolute winner codes remain fragile at larger noise.
The selective learned subspace suppressed more actual TRAIN residual
energy than isotropic matched displacement, but isotropic actually
generalized better. Full best upstream with greater weight movement.
No evidence low-rank covariance estimation itself is the superior
held method.

All EC gate known wrong/novel admission counts zero on this **ordinary**
panel. Exact DG/locked raw known wrong old/new and novel:
native5/12/12; learned9/6/11; random9/12/9; isotropic6/11/17;
full3/9/12. Recurrent guarded CA3 retention all modes abstain.
Full unguarded old/new wrong1148/1755 and novel mapped1204;
native1197/1656 and novel1264. Neither full nor equal-displacement
isotropic gives simultaneous old/new CA3 identity improvement.
Learned old unchanged/new117 but wrong1413/2172 and novel1494.
No safe end-to-end admission.

Causal read cut: restoring ONLY the original EC phase weight matrix
on retained clone exactly restores *all* native EC outputs, DG masks
and raw CA3 writer codes. Learned downstream CA3 retains counts
70/117 even with original encoder restored; full returns55/94.
Therefore a real upstream causal improvement exists but does not
automatically change the dominant recurrent attractor.

### Extra adversarial geometry stress: structured novel lures

After fitting, replay exact training on all 20 owners in four modes
(native, learned, isotropic, full). For each of 400 clean sources sample
an independent direction in the protected nullspace, on the same
input-RMS sphere, at Euclidean RMS distances .4,.7,1.0; these are
synthetically designated **different-event lures**, not proof of
semantic differences. All inputs differ from TRAIN; no label enters
read or fit. Additional exact native read-only stress, same across
arms. 1,200 lure queries/arm (400 each noise). EC diagnostic gate
admits 0/1,200 each native, learned and isotropic; full admits **one**
at .4 (source-matched). DG/locked raw gate admits native7, learned14,
isotropic9, full15 across 1,200. Thus ordinary novel zero for EC is
not universal safety. Full flattening trades invariance for possible
overgeneralization; apparent clean/neighbor overlap is not source proof.

## Verification

- 5,600 arm post-prefix learning ticks plus 1,360 shared prefix
  and acquisition ticks; 61,600 primary physical read and 11,200
  additional paired causal read ticks. 2,616 independent native
  replay ticks. Extra stress replays 4,880 training and 4,800 read
  ticks, separately charged. Current phase has 6,960 primary learning
  and 72,800 primary+causal read ticks.
- Independent NumPy SVD for protected span/selected learned subspace,
  reconstruct FP32 EC weights, verify exact actual prefix checks,
  native EC/DG source provenance, every CA3 Hebbian increment and
  output/rank/threshold on held panels. Independent unscoped native
  replay validates actual EC and CA3 hashes; evidence is component
  native CPU, not Flat self-sufficient language.
- 3 focused tests pass; full CPU/NightLab and GitHub CI separate.
- Runtime source SHA `566be5670f7083a8942820ead6acc7ebf36346d48a8103d9c286bf7f892b3621`.
  Primary receipt SHA `e30007a9067e011de28a0192248ca485d354aef60530617dba571de510010859`
  (join ordered gzip parts); raw lure JSON SHA
  `9114c7326556e1464c9e175d582477a543113835e1667bda6bdac27fb4a6bb69`.
  Prior CXLII DEV SHA `1c051b6546f190b21187683875da4130d8a5374c19f1cc81d6db44d6de1f05e7`.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python tools/probes/cam_ec_residual_shrink_probe.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --out /tmp/147-held.gz
python tools/probes/cam_ec_residual_shrink_audit.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --raw /tmp/147-held.gz --out /tmp/147-audit.json
python tools/probes/cam_ec_residual_lure_audit.py --raw /tmp/147-held.gz --out /tmp/147-lures.json
python -m pytest -q tests/test_cam_ec_residual_shrink.py
```

**Decision:** retain default native behavior. A protected geometric
transformation can improve actual EC and DG component recall and is
worth retaining as a detached candidate. Upstream improvement does
not establish end-to-end correctness and the structured lure exposed
false admission. Next study whether native recurrent basin
competition can exploit the improved cue geometry, at fixed weights
and physical tick budgets, with raw-only, recurrence-only and
conflicting/novel controls; no active clamp or guard until independent
qualification.
