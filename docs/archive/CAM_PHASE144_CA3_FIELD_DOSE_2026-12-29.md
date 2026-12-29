# CAM CXLIV — actual recurrent-field dose and protected sign witnesses

**Research only / default-off / not admitted.** Parent CXLIII
`942acbd8a326f7cf437402200da548e7a67d68e2`. CXLIII demonstrated that
redundancy suppression alone reduces matrix changes but can damage old
recognition. [Selective consolidation via recall-gated plasticity](https://pmc.ncbi.nlm.nih.gov/articles/PMC11257680/)
motivates checking the actual state of a memory rather than frequency or
input similarity. [Complex synapses and memory systems](https://pmc.ncbi.nlm.nih.gov/articles/PMC4697483/)
motivates separating plasticity and retention. Neither source validates
the native-specific engineering rule tested here.

## Mechanism

For current observed bipolar writer x, calculate actual FP32 local signed
field m=x⊙(W x) **before** native capacity decay. Unit-target mean clipped
deficit d=mean(clamp(1-m,0,1)); a familiar code may still have a positive
deficit. Update W' = clip(b^d W+dD(x), -1,1), using native capacity factor
b and Hebbian rank-one increment D(x) as in CXLIII. The code only appears
when the real native learning tick produces it, not from held labels.

Protection variant: record the actual initial observations (prefix
before curriculum), not future test outcomes. For each past code y,
mask positions with y⊙Wy > .1. Evaluate fixed fractions of proposed d
(1,.75,.5,.25,0), applying *actual FP32 capacity decay, delta and clipping*
to each candidate. Choose largest fraction with zero masked positions
changing to negative signed field at that update. Store candidate hash and
validate the committed actual matrix equals the certified proposal.
This only certifies a **one-step local sign witness** at that update.
The mask can change over time, fragile near-zero positions are not
protected, later full native distractor writes are not protected, and it
does not certify attraction from corrupted cues, final stopping,
knowledge correctness or whole-organism memory.

Exact explicit disposable nesting in native writer, bounded prefix and
history. No default-mode changes, no live enabling, no G3 or CUDA claims.
The extra field and candidate computation is not a speed improvement.

## Fresh native experiment

New untouched seeds 2437,2441,2447; 12 fixtures with EC32/new8 and
EC128/new16, iid/cluster, 128 DG and CA3, native capacity17. Same physical
mixed-view schedule from CXLIII: first clean old/new observations, four
per-new-family rounds (two repeated clean, two low-phase geodesic variants),
then eight identical full-strength distractors. Eight arms (native,
CXLIII adaptive, field deficit, protected field, and separate mass-matched
uniform/shuffled controls for each field mode). Each yoke preserves
delta mass and the log-decay mass per native-capacity band. Yokes are
retrospective controls, not policies; no held answers alter selection.
Prior CXLII DEV CA3 gate 112/128 with gap24 and concept score .65 gap .05
unchanged. All arms use identical actual native source codes and paired
read panels (old960/new1440/novel960 each stage). Read-only cloned state;
exact unique top Hamming to first clean writer references is an external
diagnostic, not native rejection. No teacher answer enters inference.

| Arm | Active events | Nonzero deltas | Delta mass | Decay log mass / log(b) |
|---|---:|---:|---:|---:|
| Native | 576 | 576 | 576 | 570 |
| CXLIII adaptive | 576 | 214 | 176.9781 | 176.9781 |
| Field deficit + each yoke | 576 | 576 | 229.4725 | 228.3260 |
| Protected field + each yoke | 576 | 576 | 154.4244 | 153.2779 |

Field deficit lowers proposed effective mass by 60.16% relative to native,
but does not skip any physical learning or nonzero matrix changes here.
Protected variant limits 286/576 proposals, checks 1,088 candidates,
preserves 1,346,434 robust old-prefix **bit-instances across repeated
updates** (not distinct bits or unique facts) with no negative sign crossing
inside the certified masked set at acceptance. Its unprotected field
proposal mass under its own weights was 222.7089, realized154.4244
(-30.66%). Field receipts reproduce FP32; separate FP64 oracle max
difference 6.21e-7. Actual post-matrix SHA matches every selected proposal.

### Retention after distractors

| Arm | Old unique correct | New unique correct | Old/New bit accuracy |
|---|---:|---:|---:|
| Native | 50 | 61 | 36.26% / 34.43% |
| CXLIII adaptive | 50 | 65 | 35.25% / 34.87% |
| Field deficit | 40 | 61 | 35.21% / 34.50% |
| Field uniform | 40 | 69 | 35.60% / 34.17% |
| Field shuffled | 40 | 80 | 35.59% / 34.19% |
| Protected field | 30 | 70 | 35.17% / 34.30% |
| Protected uniform | 30 | 60 | 35.21% / 34.14% |
| Protected shuffled | 32 | 60 | 35.31% / 34.26% |

All modes have zero guarded CA3 retention correct, wrong and novel
admissions (complete guarded abstention). Unguarded protected old/new
wrong 770/1130, novel mapped to known800; native wrong829/1297 and novel880.
Reduced wrong counts also reflect ties, not proof of recognition.
Native post five gated correct new and one wrong; all other post gates
abstain. Field deficit does not beat the matched shuffled control;
protected beats its yokes on new exact count but loses old versus native.
No qualified simultaneous improvement, even with exact local sign witness.
Keep default native behavior.

### Causal near-cue basin check (additional diagnostic)

To separate code support from true basin behavior, replay the exact
training chronology of six IID owners (three seeds, two widths) for
adaptive, field deficit and protected field. At every active event
clone the exact pre-write owner and perform two actual read-only ticks
on independent nearby raw observations at RMS .1 and .2. The actual
writer code of that event is used only for scoring after the read;
compare its Hamming overlap with all other **distinct** preceding
actual writer codes. No query enters training or dosing.
All training receipts reproduce exactly; cloned learned SHA unchanged.

| Mode | Additional reads | Unique correct | Rival closer | Tie |
|---|---:|---:|---:|---:|
| CXLIII adaptive | 576 | 30 | 524 | 22 |
| Field deficit | 576 | 14 | 556 | 6 |
| Protected field | 576 | 15 | 556 | 5 |

Of adaptive's 346 low-dose (<=.1) queries, only 18 uniquely favor the
current writer, 318 favor a rival, 10 tie. The field methods have **no**
low-dose queries in this panel. Raw cue overlap across all 576 queries
per arm is 42,893/73,728 bits (58.18%); recurrent output 25,385/73,728
adaptive, 25,219 field and 25,170 protected. Strong exact-source local
fields or unchanged old sign bits therefore fail to establish useful
near-cue basin recovery. Diagnostic read cost is additional and cannot
be claimed as reduced training work.

## Verification

- 7,296 actual training and 57,120 actual primary read ticks across
  12 paired fixtures. 1,368 training replay and 1,728 additional read
  ticks in basin diagnostic, separately charged. No extra inference
  read used during primary training.
- Independent audit replays every native FP32 W update, exact delta and
  decay, exact source and bit overlap, verifies yoke masses and recomputes
  candidate protection and achieved hashes. 536 native unscoped ticks
  match actual outputs; 888 paired native CPU ticks against pinned
  pre-dose parent store method d87d81f match learned SHA and native output.
- 15 focused tests pass including existing alternate writer tests.
  Full CPU/NightLab and GitHub CI are separate.
- Runtime source SHA `ce4748d6b6a677d3d51fa7a0f23b5bbd5b6cb6d8ba118611114f5490b9607258`.
  Primary receipt archive SHA `edf4bfd8bfbf9456c6a6114d7c2fb5c5d941ff3a2ff10805f22841c8157c6fe7`
  (join ordered gzip parts); basin SHA `152f5e242bfcf42ae4cde02fc4e00d6cc1d360989c5a1b7ba79bb59a24c2f74a`.
  Prior DEV SHA `1c051b6546f190b21187683875da4130d8a5374c19f1cc81d6db44d6de1f05e7`.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python tools/probes/cam_ca3_field_dose_probe.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --out /tmp/144-held.gz
python tools/probes/cam_ca3_field_dose_audit.py --prior-dev docs/archive/cam_phase142_curriculum_dev_2026-12-29.json.gz --raw /tmp/144-held.gz --out /tmp/144-audit.json
python tools/probes/cam_ca3_field_basin_audit.py --raw /tmp/144-held.gz --out /tmp/144-basin.json
python -m pytest -q tests/test_cam_ca3_field_dose.py tests/test_cam_ca3_dose.py tests/test_cam_ca3_auto_writer.py tests/test_cam_ca3_information.py tests/test_cam_ca3_subspace.py
```

**Next hypothesis:** tackle the actual basin instead of merely regulating
write dose. Use an attested canonical writer and multiple independent
physically observed TRAIN cues for local CA3 heteroassociation, with
matched auto-associative and wrong-pair controls, exact same physical
budget, and held variant recovery. Family/cue provenance is TRAIN-only;
unknown or conflicting contexts must not be assigned a canonical code.
This does not justify active source or speech policy.
