# CAM CXLV — physical TRAIN canonical association and matched target controls

**Detached native Hippocampus research only; not admitted.** Parent
`49310f4fcd2302893dbffe2ee2b5648788db7ece` (CXLIV). No native live hook,
no main change, semantic acceptance, free language, G3 or CUDA claim.

[Heteroassociative storage of hippocampal pattern sequences](https://pmc.ncbi.nlm.nih.gov/articles/PMC5755486/)
discusses complementary associative dynamics; [Memory Storage Fidelity in
the Hippocampal Circuit](https://pmc.ncbi.nlm.nih.gov/articles/PMC4425359/)
distinguishes recurrent completion from hetero-associative pathway
contributions. [Tracking the Flow of Hippocampal Computation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4792674/)
motivates actual corrupted-cue recovery, not just clean-state support.
These are mechanistic motivations, not evidence that the present
input/target family construction or rule is biological or semantic.

## Method and physical provenance

CXLIV showed robust one-step sign witnesses did not establish usable
attractor basins. Existing native `ca3_retrieve` contains distinct
auto-associative and hetero-associative matrices. The latter is driven
by a **nonnegative continuous** native CA3 cue, whereas the existing
`ca3_store_pair` writes bipolar cues and also writes the target into
CA3 auto memory. To isolate the native associative pathway, retain
identical normal auto-writes across all arms and explicitly update only
the existing association matrix *after* a verified native physical
learning event in a disposable research trial. This is additive extra
association computation/writes, not an equal total number of synaptic
updates; all arms consume the same physical training ticks.

A shared TRAIN-only pass creates the ordered manifest of actual observed
input, bipolar writer code and reconstructed continuous cue with typed
hashes. The reconstruction uses actual native EC/DG projection and tick
state, is verified against the actual recorded native writer, and is
independently replayed from returned DG outputs. Explicit TRAIN family
metadata designate the first actual clean source writer as canonical.
No held inputs/labels enter the manifest. Known source collisions are
checked over the entire TRAIN stream: ambiguous canonical code or
source appearing with different family metadata is rejected before
association. This is **offline training-manifest ownership**, not an
online inference guard or proof of truth of the labels. The shared
acquisition physical ticks are separately charged; the association
trial pins the plan hash and actual per-tick cue and owner hashes.
It rejects stale plans, duplicate receipts, mismatched source, altered
association matrix and incomplete trials. No runtime network hook
added.

Let actual current cue be c (nonnegative), x=bipolar(c), and actual
canonical observed writer y in {-1,+1}^N. Proposal
D_assoc = y qᵀ / N, diagonal zero, A <- clip(A+D_assoc,-1,1).
Compare q=x (bipolar native-like), q=√N c/||c||, and
q=√N(c-mean(c))/||c-mean(c)||. Normalization matches the proposed
Frobenius norm (including exact diagonal removal, since y_i²=1).
Self and wrong-target controls use the same q, exact sources,
same number of updates and norm, but target the observed cue's own
bipolar code or a predeclared cyclically deranged *distinct* canonical
target among eligible TRAIN families. These negative controls do not
apply to live owners. Native auto W remains bit-identical across all
arms. Independent held read-only native ticks use no label; first-cue
reference Hamming unique top is a detached diagnostic, not native
acceptance. The earlier CXLII DEV CA3 gate 112/128 plus gap24, and
concept-cell gate .65 gap .05, stay locked unchanged.

## A. Primary independent physical comparison

Five fresh seeds 2459,2467,2473,2477,2503; two EC widths 32/new8 and
128/new16; iid and clustered synthetic continuous families, total
20 fixtures, native DG/CA3 128, capacity17. Eight old and n new have
one common clean native presentation each. Four subsequent shuffled
rounds (one clean repeated, three independent low-phase geodesic
TRAIN variants per new family), plus eight distinct distractors
learned normally. No association during initial or distractor
phase. Each arm uses 56/96 actual learning ticks. Held panels use
fresh directions at raw RMS 0,.1,.2,.4,.7, two per family, old1600,
new2400, novel1600 per arm/stage. At noise0 the original clean input
is intentionally repeated; do not count as unseen variant.

935/960 curriculum TRAIN observations accepted by the shared manifest;
13 rejected conflicting source, 12 conflicting canonical. All
non-native arms perform 935 association matrix changes, proposal norm
sum 931.3405; native performs zero. Extra computation is not a speedup.

Retention after distractors:

| Arm | Old unique correct | New unique correct | Old/new bit accuracy | Guarded new correct |
|---|---:|---:|---:|---:|
| Native | 79 | 74 | 36.36% / 34.92% | 0 |
| Bipolar | 111 | 77 | 36.09% / 34.71% | 0 |
| Continuous | 15 | 177 | 64.15% / 66.49% | 0 |
| Centered | 73 | 219 | 39.88% / 43.69% | 14 |
| Self continuous | 25 | 173 | 64.12% / 66.05% | 4 |
| Wrong continuous | 18 | 159 | 64.10% / 66.12% | 0 |

High continuous bit accuracy is also achieved by wrong targets;
no evidence it implies source-specific retrieval. Centered improves
unique new recognition but old declines and the locked gate
**admits six wrong old, three wrong new and eight novel**. Self
continuous admits one wrong new and one novel. The native, bipolar,
continuous and wrong continuous gates abstain at retention. Native
unique new count by noise is 16/14/14/15/15; centered
122/40/18/20/19. Most centered gain is the clean repeated observation;
unseen high-noise improvement is small. Unguarded centered 1209
wrong old,1645 wrong new,1268 novel mapped to known, with ties
counted separately. No safe policy.

Causal ablation: on retention clone, zero only learned association
matrix before identical held native ticks. For bipolar, continuous
and centered all 16,800 ablation CA3 output hashes exactly match
native. Thus numerical effects originate in the learned association
channel, not effective auto-association or modified physical cue.

## B. Fresh centered-specific target control

A's centered result prompted a new locked comparison on disjoint
seeds 2511,2521,2531, 12 fixtures of same geometries. Four arms:
native, correct centered, self centered, wrong centered. No threshold
adjustment; same source/pair budget in each learned arm, explicit
detached negative-control intervention after native manifest check.
All 576/576 TRAIN curriculum pairs eligible on this panel; each
non-native arm has exactly 576 association changes, proposal norm
sum 573.7456. Old960,new1440,novel960 per arm and stage.

| Arm | Old unique correct | New unique correct | Old/new bit accuracy | Guarded new correct |
|---|---:|---:|---:|---:|
| Native | 30 | 82 | 35.86% / 35.37% | 0 |
| Correct centered | 37 | 169 | 41.24% / 45.32% | 10 |
| Self centered | 43 | 167 | 42.15% / 46.00% | 12 |
| Wrong centered | 41 | 77 | 39.60% / 42.04% | 0 |

Correct centered beats wrong target on each held seed (new 66/41/62
vs32/16/29), but essentially ties self centered (66/40/61).
Thus aligned association matters against deliberately wrong pairing,
but the specific canonical relationship has not demonstrated a
benefit over reinforcing its own cue. Correct centered's 87-count
new gain versus native includes 78 from clean input, while unseen
noise .1 gain 18, .2 -3, .4 -5, .7 -1. Self-centered similarly
concentrates gain on clean/.1. Correct centered locked gate admits
one wrong old, one wrong new and two novel; self centered three
wrong old, two wrong new and one novel; wrong centered three
wrong old, seven wrong new and one novel. Unguarded correct centered
804/1104 wrong old/new and 857 novel mapped to known. Zeroing
the association matrix reproduces all 3,360 matched native CA3
output hashes. No safe or semantic admission.

## Verification and reproducibility

- A: 9,120 actual arm training ticks, 1,520 shared physical
  manifest ticks, 72,800 primary native reads, 16,800 causal ablation
  reads. B: 3,648 arm training, 912 shared manifest, 30,240 primary
  reads, 3,360 ablation reads. Combined 15,200 actual training
  ticks including shared acquisition and 123,200 actual read ticks
  including ablation. Eight fresh seeds, 32 independent fixtures.
- Independent audit: exact manifest pin, ambiguity classification,
  input and writer code provenance, every native auto SHA and actual
  association before/delta/after hash, norm equality, held bit ranks
  and thresholds, output hashes, and exact causal ablation.
  Independently reconstructed unscoped native replay 3,216+2,144
  ticks matches actual native outputs and observed continuous source.
- 6 targeted tests passed, including wrong semantic target controls,
  physical code collisions and fail-closed wrong/stale pin, duplicate
  receipt and association alteration. Full CPU/NightLab and GitHub CI
  are separate post-publication qualifications.
- Runtime source SHA `c86d33c0022e6f789dbb2d313b8e22b33a2f6c49d32a711382723e94237ba445`.
  Primary receipt SHA `bc277de363ec8521da76c1fab0acb5569bb7424a9ed8da756579bdcbaed3d71f`;
  fresh centered control SHA `c350583e66f73510357876cc5d2f92027c7068945b12cfbc953b925d755f2423`
  (join ordered gzip parts). Prior DEV SHA `1c051b6546f190b21187683875da4130d8a5374c19f1cc81d6db44d6de1f05e7`.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python tools/probes/cam_ca3_canonical_assoc_probe.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --out /tmp/145-held.gz
python tools/probes/cam_ca3_canonical_assoc_audit.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --raw /tmp/145-held.gz --out /tmp/145-audit.json
python tools/probes/cam_ca3_centered_control_probe.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --out /tmp/145-centered.gz
python tools/probes/cam_ca3_centered_control_audit.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --raw /tmp/145-centered.gz --out /tmp/145-centered-audit.json
python -m pytest -q tests/test_cam_ca3_canonical_assoc.py
```

**Decision:** no admission. The association channel causally improves
some actual native recall, but matched target controls show little
evidence of canonical-specific generalization and unacceptable novel
admissions. Next investigate the *upstream EC→DG code discontinuity*
with actual learning-only source geometry: bounded local adaptive
separation/metric or contrastive neighborhood learning, comparing
fixed encoder with exact native writer states at equal physical
budget, unknown controls, old retained source and independent
held cue recoverability. Increasing associative matrix weights alone
is not supported.
