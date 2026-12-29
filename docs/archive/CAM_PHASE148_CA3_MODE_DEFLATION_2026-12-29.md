# CAM CXLVIII — native CA3 recurrent common-mode competition

**Detached read-only native Hippocampus study; not admitted.** Parent
`d79be626666eee0bdd80abdccfc79cb56e478c5d` (CXLVII). No persistent
training changes, production hook, main merge, G3, CUDA or language claim.

## Rationale and mechanism

CXLVII improved actual EC/DG geometry but the native recurrent
output was largely insensitive to variations in the input. Correlated
patterns can generate common-mode dominance and spurious attractors:
[Uninformative memories will prevail](https://pmc.ncbi.nlm.nih.gov/articles/PMC2639861/),
[capacity for correlated semantic memories](https://pmc.ncbi.nlm.nih.gov/articles/PMC7512385/),
and [recurrent connectivity and CA3 coding](https://pmc.ncbi.nlm.nih.gov/articles/PMC11581023/)
motivate causal tests of the recurrent matrix. Current work is not
a reproduction of those models.

For a fixed actual learned symmetric zero-diagonal CA3 matrix W,
choose unit direction q, P=I−qqᵀ. The temporary effective recurrent
operator is sym(PWP) with diagonal reset to zero, materialized FP32
on a disposable read clone, retaining native matrix structure.
Equivalent expanded form W−q(Wq)ᵀ−(Wq)qᵀ+(qᵀWq)qqᵀ before
diagonal removal. Diagonal removal can leave nonzero Rayleigh
coefficient; measure it instead of claiming exact annihilation.
No held labels or target vectors enter q. All native learning W is
unchanged and bound by exact SHA; no owner persists the operator.
Native physical step with the temporary matrix produces the output
and normal CA1/etc computations; no post-hoc output selection, forced
answer, additional native recurrence iterations or source lookup.
Read diagnostics charge all arms an identical number of physical
ticks. Matrix projection/eigenanalysis is extra computation, not a
latency claim. Matrices during read deliberately differ, but the
underlying learned weights, original input, EC/DG and training remain
identical across arms for a given encoder.

Six fixed arms: native unchanged; uniform q; mean of actual
TRAIN bipolar native writer codes q (source receipts incl distractors,
not class labels); top eigenvector of W; independent random unit q;
and global gain-matched control W_scaled=W ||PWP_zero_diag||_F/||W||_F
using principal deflation norm. Rank-matched random controls
direction; gain control separates global recurrent attenuation from
selective mode removal. All arms locked before held evaluation.
Previous CXLII diagnostic gate overlap112/128 gap24 unchanged.

## Physical training and paired held reads

Five fresh seeds 2633,2639,2647,2657,2659; EC32/new8 and EC128/new16;
iid/cluster, 20 fixtures, native DG/CA3=128 capacity17. Two encoder
conditions: unchanged native and CXLVII full-complement phase
shrink, using actual clean prefix and independent TRAIN raw variations
(two RMS.1, two RMS.2 per new family, four shuffled rounds).
Shared original prefix and extra TRAIN acquisition are charged;
both arms then learn identical physical variant rounds and eight
distractor observations from the common prefix. EC protection checks
same as CXLVII, reject candidate on drift or prefix mask mismatch.
Actual writer sources attest q. Each learned owner independently
runs six matched read clones over independent held directions
RMS0,.1,.2,.4,.7, two per source, old1600/new2400/novel1600 per read
arm. Noise0 is intentionally repeated clean source, not a novel
observation. Exact unique top comparison to the initial actual clean
writer code is detached diagnosis; native no-scope does not have
this reject decision.

## Held results

| Encoder | Operator | Old unique correct | New unique correct | Old/new bit accuracy |
|---|---|---:|---:|---:|
| Native | native | 69 | 85 | 36.99% / 36.28% |
| Native | uniform | 129 | 200 | 52.09% / 52.36% |
| Native | writer mean | 130 | 161 | 51.57% / 51.47% |
| Native | principal | 153 | 165 | 50.75% / 50.83% |
| Native | random | 91 | 106 | 37.02% / 36.25% |
| Native | gain matched | 74 | 87 | 37.03% / 36.31% |
| Full EC | native | 77 | 78 | 37.27% / 36.41% |
| Full EC | uniform | 137 | 211 | 52.41% / 52.25% |
| Full EC | writer mean | 145 | 219 | 52.04% / 52.01% |
| Full EC | principal | 124 | 207 | 50.81% / 50.67% |
| Full EC | random | 107 | 70 | 37.10% / 36.30% |
| Full EC | gain matched | 79 | 72 | 37.29% / 36.45% |

Writer-mean/full EC new recognition improves every seed
(1/30/10/29/8→49/50/40/47/33); by noise native17/16/15/16/14
→100/54/27/19/19. Largest gain on clean repeats and .1 noise,
limited gain on larger perturbations. 5,556/5,600 actual native
output hashes changed by mean operator in full encoder. Mean
operator ratio of effective/learned matrix norm .7704; principal
.7526, global gain .7526 (exact matched up to FP32), random .9908.
Full encoder average principal eigenvalue 2.4523→1.2442 for writer
mean, →1.2068 principal, →1.8413 gain, →2.4266 random. Principal
vector absolute alignment to observed writer mean .9105. Native
encoder similarly high alignment .9116. The read intervention
establishes directional common-mode evidence, not merely global
gain or arbitrary rank reduction.

However all full EC locked CA3 gate decisions abstain, including
known cases. With native encoder, uniform admits 3 correct new,
19 wrong old, 16 wrong new, 13 novel; principal 2 correct new,
1 wrong old,1 wrong new,2 novel; writer mean 1 wrong old. All
other native-encoder retention gates abstain. Unguarded full mean:
old/new wrong1264/1867 and 1404 novel mapped to known.
No safe gate or language claim.

Direct raw source still dominates: full encoder old566/new787
unique correct, locked 352/517 correct, 8/7 wrong, 11 novel.
The mean mode recovers 44 old and 70 new raw misses, but loses
465 old and 638 new previously raw-correct cases. Native encoder
mean recovers42 old/55 new raw misses, loses367/559 raw successes.
This is a meaningful causal rise over recurrence baseline, not
candidate for activation compared to raw cue. Read-time common
mode removal alone fails to reconstruct most specific memories.

## Verification

- 2,240 actual post-prefix arm training ticks, 1,360 shared physical
  prefix/acquisition, total 3,600 actual learning ticks. 67,200
  paired actual native read ticks across two encoders, six operators,
  20 fixtures. Every read arm's actual EC/DG/raw cue hashes equal
  its encoder's native comparator. No original learned owner
  modification, fixed tick count.
- Independently reconstruct every actual native Hebbian update,
  all effective matrices including diagonal/symmetry, NumPy PWP
  oracle, verify direction and Rayleigh values, eigenspectrum,
  gain match and held Hamming scores. 2,992 independent unscoped
  native replay ticks match native learned state and CA3/EC outputs.
- 3 focused tests passed; full CPU/NightLab and GitHub CI separate.
- Runtime source SHA `34a32cc1b5628070530ff550ee4a3331ef4f145be9c6a4086b886acd8a929f02`.
  Primary receipt SHA `b9d74a03a7ce6c19ba28e5ec0cb9773aa9425119502ff368924dcfd73120eb39`
  (join ordered gzip parts); prior CXLII DEV SHA
  `1c051b6546f190b21187683875da4130d8a5374c19f1cc81d6db44d6de1f05e7`
  (actual prior checksum stored in receipt).

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python tools/probes/cam_ca3_mode_deflation_probe.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --out /tmp/148-held.gz
python tools/probes/cam_ca3_mode_deflation_audit.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --raw /tmp/148-held.gz --out /tmp/148-audit.json
python -m pytest -q tests/test_cam_ca3_mode_deflation.py
```

**Decision:** keep default native. Directional deflation isolates one
real bottleneck and improves actual recurrence relative to baseline,
but cannot establish source correctness, and raw evidence is still
stronger. Next investigate causal online **covariance-centered native
Hebbian learning**, with running actual writer mean, preserving
old trace and effective storage budget; compare standard Hebb,
covariance/blend and matched global plasticity controls on fresh
native EC and improved EC owners. Prevent dominant biased mode
during acquisition instead of removing it afterward.
