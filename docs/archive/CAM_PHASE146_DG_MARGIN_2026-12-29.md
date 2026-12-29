# CAM CXLVI — physical EC→DG competitive margin learning

**Detached native Hippocampus study; not admitted.** Parent
`1ae4dabb2f564edcd1917804c5526ac95e2d88bb` (CXLV). No production hook,
main merge, G3, CUDA, or Flat language claims.

## Rationale

CXLV found associative recall gains concentrated on clean/small-noise
cues rather than robust canonical generalization. [Competitive learning
of DG fields from EC inputs](https://pmc.ncbi.nlm.nih.gov/articles/PMC2678203/),
[re-evaluation of pattern separation](https://pmc.ncbi.nlm.nih.gov/articles/PMC7028396/),
and [synaptic competition and interfering memories](https://pmc.ncbi.nlm.nih.gov/articles/PMC10235910/)
motivate testing learning in the sparse upstream circuit.
[Continuous Subspace Optimization for Continual Learning](https://papers.neurips.cc/paper_files/paper/2025/hash/1663fba7b56da1e96bed6e30546a07b0-Abstract-Conference.html)
motivates preserving old input subspaces; the specific algorithm below is a
native engineering experiment, not a reproduction of those studies.

Native DG computes scores s=W e−threshold from gated EC input e and
hard top-k (k=2 in these fixtures). A TRAIN family is assigned its first
actual clean winning set (no invented code). Let p be its weakest
target winner, n be the strongest competing non-target row; signed
gap g=s_p−s_n. Let u=e for unrestricted learning, or
u=(I−QQᵀ)e for protected learning with Q spanning all common initial
actual gated EC inputs. The update W_p += αu, W_n -= αu, with
α=min(.2/||u||, (.25−g)/(2 eᵀu)) when gap<.25 and the direction is
nondegenerate; otherwise no update. It is the two-row minimal-norm
direction for that pair margin under the fixed cap. The pre/post
scores are measured, not declared. No complete separation guarantee
follows from one pair update. Q is computed in FP64; actual matrix is
FP32. Protected rows must maintain max score drift from initial
weights below 2e-5 for the entire observed prefix; otherwise fail.
Random-subspace control uses same-rank random orthonormal Q; wrong
target control uses a deterministic cyclic swap of distinct eligible
new family DG masks under the actual protected Q.

Native learning runs before the detached DG weight update on each
physical TRAIN observation. The source receipt, actual gated EC,
returned DG winners, reconstructed native bipolar CA3 writer and
matrix ownership are verified. No held label, response or later
observation enters this update. Exact duplicated initial DG masks are
abstained, not silently assigned. No native neurogenesis during these
short schedules; extra projection/SVD and updates are additional
computation under a matched number of physical observations, not
a speedup or equal measured update mass.

## Fixed physical experiment

Fresh seeds 2539,2543,2549,2551,2557; EC32/new8 and EC128/new16,
iid and four-cluster inputs; 20 fixtures, native DG/CA3=128, capacity17.
Common eight old and n new clean physical learning observations.
Four fixed shuffled rounds per new source (clean, low-phase geodesic
TRAIN view, raw independently directed RMS .1 and .2 views), then
eight full native distractors. All arms 56/96 actual learning ticks,
same input order; fixed native, free margin, protected, random-subspace,
wrong-protected. Labels are synthetic TRAIN metadata, not language
or semantic facts. No held labels at native inference. Held panels
use independent raw directions, levels 0,.1,.2,.4,.7, two observations
per old/new/novel family; noise0 is intentionally the repeated clean
observation. Old1600,new2400,novel1600 per arm/stage. DG identity metric
is unique best overlap with observed canonical mask; strict DG gate
requires exact two winners and unique best. CA3 and raw CA3 decisions
use existing CXLII locked diagnostic gate overlap112/128 gap24, not a
production safety gate. Concept thresholds fixed from same prior DEV.

| Arm | Eligible physical events | Nonzero DG updates | Sum row-norm | Max prefix score drift |
|---|---:|---:|---:|---:|
| Native | 956 | 0 | 0 | 0 |
| Free | 956 | 791 | 115.4163 | 1.94458 |
| Protected | 956 | 680 | 129.2397 | 4.3742e-7 |
| Random subspace | 956 | 791 | 121.0556 | 1.73981 |
| Wrong protected | 956 | 717 | 143.2427 | 5.0178e-7 |

Four of 960 curriculum events have ambiguous canonical mask. All counts
of physical events remain unchanged; different variants consume
different actual update mass. Protection does exactly what it certifies
(linear prefix scores), not unseen robustness. Mean actual selected
pair margin increase summed over events: free 1251.98, protected990.13,
random1119.20, wrong1052.65. This is training local margin improvement,
not a held result.

### Retention after distractors

| Arm | Unique DG old/new | Strict DG old/new | Raw CA3 identity old/new | Recurrent CA3 identity old/new |
|---|---:|---:|---:|---:|
| Native | 418 / 596 | 334 / 498 | 474 / 673 | 108 / 60 |
| Free | 388 / 625 | 291 / 520 | 452 / 714 | 93 / 100 |
| Protected | 420 / 594 | 334 / 498 | 477 / 681 | 96 / 80 |
| Random subspace | 373 / 621 | 281 / 516 | 442 / 708 | 62 / 104 |
| Wrong protected | 415 / 595 | 333 / 498 | 472 / 679 | 108 / 67 |

Strict DG and raw CA3 exact gate counts coincide here, including errors.
Native old wrong9/new wrong8/novel false10; free11/8/12;
protected9/6/12; random12/9/12; wrong-protected9/12/14.
All recurrent CA3 guarded retention old/new/novel decisions abstain.
Protected shows no improvement over its wrong-target control on exact
new DG. Unrestricted new strict +22 vs native, old −43; most improvement
at noise .1 (16→38), at .2 (4→5), .4 (0→1), .7 (0→0); clean
(478→476). Protected exactly matches native across the five new
strict DG noise counts. The random subspace control almost matches
free at new DG and beats it on unguarded recurrent new; no robust
new-old benefit. Mean DG overlap old/new: native .2609/.2531,
free .2459/.2704, protected .2609/.2554, random .2419/.2690,
wrong .2606/.2537. No safe admission.

### Actual causal cut and recurrence-collapse diagnostic

Restore ONLY initial EC→DG W on a retained disposable clone, preserve
learned CA3 W, and run paired actual read ticks for free and protected.
DG/raw exactly revert to same native baseline. The learned CA3 old/new
top counts (free93/100, protected96/80) remain unchanged, despite
free having 623/5600 DG outputs changed by the cut, and protected535/5600.
Only 88 and 89 respective actual CA3 output hashes change; every such
change has a changed DG code. Thus in these fixtures native recurrent
output is largely insensitive to actual input-code changes. This does
not prove causal insensitivity in all load regimes.

Secondary no-new-tick diagnostic of orientation on actual recorded
native retention CA3 bits: a cue-oriented global sign flip (select
orientation with greater Hamming agreement to the actual raw cue,
no target labels in selection) raises native-arm new bit accuracy
35.64%→64.36% but unique new identity60→109 and old108→49; raw new
673, old474. All oriented terminal locked decisions abstain. Continuous
association CXLV's high bit accuracy was also shared by wrong-pair
controls. Global polarity alignment is not sufficient and should not
be admitted. Secondary diagnostic is a post-hoc check, not an actual
new read policy.

## Verification

- 7,600 physical arm training ticks, 61,600 primary physical read
  ticks, 11,200 additional causal ablation read ticks, 20 fixtures.
  No additional physical ticks for the secondary orientation analysis.
- Independent audit: all observed DG sources/input hashes, exact
  per-event CA3 Hebbian matrix replay, reconstruct selected target and
  rival, exact FP32 delta and postweight SHA, prefix SVD span and
  orthogonal rank; FP64 step scalar tolerance 1e-12 (QR contiguous vs
  noncontiguous dot gives one ULP difference, actual FP32 updates
  exact). Recompute exact held DG/rank/raw/CA3 bits and locked gates.
- 2,680 extra unscoped native replay ticks match actual DG and CA3
  outputs with independently reconstructed upstream weight trajectory.
- 4 focused tests pass. Full CPU/NightLab and GitHub CI separate.
- Runtime source SHA `db1381cddc9847cc6413a382009c475b7634ec986f580df30ce85aaaef8014ea`.
  Primary receipt archive SHA `8e6b527551cf18b35d621bbbe2e910b75988b9ef6b7b4e179a0e22bcb9b778d1`
  (join ordered gzip parts); collapse diagnostic SHA
  `804671c2e0930c447d3403e00b2433da76161135bfa6f4463de77d691d907357` (verified checksum
  below). Prior CXLII DEV SHA `1c051b6546f190b21187683875da4130d8a5374c19f1cc81d6db44d6de1f05e7`.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python tools/probes/cam_dg_margin_probe.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --out /tmp/146-held.gz
python tools/probes/cam_dg_margin_audit.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --raw /tmp/146-held.gz --out /tmp/146-audit.json
python tools/probes/cam_dg_collapse_diagnostic.py --raw /tmp/146-held.gz --out /tmp/146-collapse.json
python -m pytest -q tests/test_cam_dg_margin.py
```

**Next hypothesis:** first isolate whether grid phase variance can be
reduced at its source using low-rank within-family residual suppression
orthogonal to actual clean raw prefix, with matched random-complement
and fixed encoder controls. Then test native recurrent basin
competition against raw evidence; the current exact linear guard does
not solve either and orientation flips do not recover identities.
