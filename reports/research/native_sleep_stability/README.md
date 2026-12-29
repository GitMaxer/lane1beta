# Does sleep protect a newly learned mapping?

**Exploratory result on one seed.** The original correction failed to
retain both families. The apparent decrease in drift with a common axis
reversed when measured at the actual decoder input. Keep these interventions
in the research harness.

## What changed after calibration?

| Order | Condition | Correct /16 | Heldout /8 | Kept from before | Gained | Lost | Mean deployed L2 |
|---|---|---|---|---|---|---|---|
| AB | Native sleep | 9 | 5 | 8/9 | 1 | 1 | 0.39716 |
| AB | Ordinary wake | 9 | 5 | 8/9 | 1 | 1 | 0.39728 |
| AB | Calibrated joint sleep | **13** | **6** | 9/9 | 4 | 0 | 0.39226 |
| AB | Calibrated joint wake | **13** | **6** | 9/9 | 4 | 0 | 0.39104 |
| BA | Native sleep | 10 | **6** | **10/10** | 0 | 0 | 0.34155 |
| BA | Ordinary wake | 9 | 5 | 9/10 | 0 | 1 | 0.44948 |
| BA | Calibrated joint sleep | **12** | 4 | 8/10 | 4 | 2 | 0.33542 |
| BA | Calibrated joint wake | 10 | 4 | 8/10 | 2 | 2 | 0.43940 |

**Decision.** Leave the default organism unchanged. The calibrated axis
slightly reduced drift at the decoder input in both orders. Calibration
plus supervised replay improved total accuracy, but the benefit of sleep
over matched wake depended on task order. None of the four runs passed
the per-family screen. A second seed, genuinely fresh questions and
subsequent learning are still needed before treating this as a durable
retention or generalization gain.

## Original design

All 32 free rows per order at the first and pre-sleep boundaries, including
the decision ledgers, match the corresponding [prior compensated
run](../native_continual_margin/README.md). Projector hashes match too.
This comparison does not assume identical full state across processes.

- **A first.** Native sleep kept 8 of 9 correct answers. So did frozen
  wake. `B-heldout-0-pink` changed from `blue` to `pink` and
  `B-train-0-blue` from `blue` to `red` in both conditions.
  Capped replay changed the family scores from 6 and 3 to 4 and 6.
  It fixed `B-train-1-blue` from `blue blue blue` to `blue`, but lost
  `A-train-0-tan` (`tan` → `pink`) and `A-heldout-0-red` (`red` → `blue`).
  Adding the axis lost one more B answer compared with replay alone.
- **B first.** Native sleep kept all 10 correct answers. Frozen wake lost
  `A-heldout-1-tan` (`tan` → `red`). Replay and joint each lost four
  answers and gained one. Both scored 4 on A and 3 on B.
- **Stability.** Native, axis, replay and joint generated identical raw
  onset feature hashes within each order. The axis increased mean deployed
  drift in both orders. The 15.81% and 19.38% figures below measure
  training variance along one direction, not a reduction in neural drift.
- **Mechanism.** Neither bout admitted a hippocampal SWR event. The peak
  zonal mean adenosine stayed below 0.35 even though acetylcholine reached
  its gate. Both recorded `adenosine_below_threshold_through_nrem`.
  No gate was bypassed. Native SWS transfer and supervised fitting are
  distinct from hippocampal replay. The v1 life counters are cumulative.
  Do not infer the size of an individual tagged transfer from them.

| Order | NREM physical samples | Peak zonal mean Ado | SWR episodes | SWS transferred synapses | SWS applied L1 | Pruned | REM edges |
|---|---|---|---|---|---|---|---|
| AB | 1,999 | 0.310793 | 0 | 28,666 | 274.85 | 11 | 0 |
| BA | 1,999 | 0.311807 | 0 | 26,201 | 370.89 | 30 | 0 |

## Calibration after seeing the initial AB results

With A first, **calibrated replay retained all 9 pre-sleep answers and gained
4**, including two unseen B questions. Joint sleep moved from 6/8 and 3/8
to 6/8 and 7/8. All 16 outputs matched joint ordinary wake and the late
frozen-wake correction. There is no sleep-specific accuracy advantage in
this comparison. A still scores 2/4 on heldout questions, below the 3/4
screen. Alternate wording improved from 3/16 to 6/16, with only 1/8
complete color pairs. For example, the new wording of both colors of
`novel-A-heldout-0` produced `tan` twice, replacing two immediate stops.

For A first, the anchored axis reduced mean deployed L2 from 0.39716 to
0.39226 (1.23%). Heldout L2 fell from 0.37513 to 0.37175. The native
cortical features did not change across sleep arms. The axis gave no
additional correct answers over calibrated replay. This is a small
readout effect measured at one boundary.

The 16 fresh teaching positions include teacher-forced STOP after a
correct prefix. Twelve initially had positive margins. Their guard
accepted the entire norm-capped step, so the guard alone cannot explain
the gain. Independent readback gave 70.38 for the installed joint loss,
compared with 34.68 for the uncapped FP64 proposal. All 50,252 unsupported
columns retained their byte hashes. The native tagged replay log marks
all 50 locators `legacy_or_missing`, which prevents attribution of that
transfer to particular lessons.

### Reversing the order

With B first, calibrated replay reached 6/8 on each family. It gained four
training answers but lost both `A-heldout-0-tan` and `A-heldout-1-tan`
(`tan` → `red` in both cases). Thus joint sleep scored 4/8 on heldout
questions compared with 6/8 after native sleep. Alternate wording also
fell from 6/16 to 5/16. Anchoring reduced actual input drift from 0.34155
to 0.33542 (1.80%). This small within-sleep effect is distinct from the
larger difference between native sleep and ordinary wake.

The matched joint update used identical projector hashes, timing and
intervention settings in sleep and ordinary wake. The two extra successes had different causes in the decision ledger.
On `A-train-1-red` the outputs were `blue` before, `red` after joint sleep
and `pink` after joint wake. On `A-train-1-tan` both branches emitted
`tan`. Sleep produced learned EOS, whereas wake returned `no_mesh_event`
on the next decision. Both joint branches kept exactly the same four heldout answers.
Native sleep already exceeded ordinary wake by one correct answer without
a fit. The joint difference was two. This single paired observation cannot
establish a general sleep mechanism or show that a particular replay
event caused either answer.

## How to read the measurements

These are disposable native Flat / Lane 1 organisms with 4 × 256 cortical units,
Coincidence SLL, public GPT-2 BPE, one CPU thread and seed 1877. No checkpoint,
private dataset, GPU, archive runtime or production configuration is involved.
The [protocol](../../../tools/probes/continual/SLEEP.md) describes the design.

- The first family receives 360 training ticks and the second 240. A and B
  each contain four training and four heldout questions. Each correct answer
  must emit the expected color and then learned EOS in free generation.
  A two-color pair needs both answers on the same object. The secondary
  alternate-wording panel is scored separately and never used for fitting.
- The acquisition check is **immediately after the first 360 ticks**. Both
  orders reached 8/8 on their first family, including 4/4 heldout. The later
  “before” row is **after the second task**, immediately before sleep.
  The provisional screen requires that first 8/8, then at least 6/8 overall
  and 3/4 heldout on **each** family. No screen authorizes a live write.
- Kept, lost and gained compare item IDs to the pre-sleep row, across both
  families. `wrong_prefix_eos` counts an EOS following a nonempty prefix other
  than the gold token alone. The free stop margin is reported only when the
  previous token matched. A calibration STOP after a forced prefix is never
  counted as a free answer.
- Native, axis, replay and joint share the first 1,999 physical NREM ticks.
  They fork at tick 2,599, pass the stock transition hook at 2,600 and
  wake at 3,600. Every branch is restored and checked. These are paired
  alternatives from a common state, not independent samples. The detached
  supervised fit takes real CPU time outside the simulated clock.
- Raw distances compare first-position features before and after the
  interval. Deployed distances compare what the decoder actually received
  at those two boundaries. Common-axis distances project both endpoints
  through the final operator, so a decrease can arise mechanically.
  Lower values alone do not demonstrate improved recall.
- The original quiet controls froze learning and applied any correction
  at the end. Only v2 also compares ordinary wake with the same relative
  timing and eligibility. Learning enabled does not imply continuous
  supervised training. Ordinary wake uses the standard zero-input tick.
  Matched raw reads across sleep arms do not imply matching state across
  sleep and wake or across fresh processes.

## A first, original design

[Raw log](ab.jsonl.gz) · [source](https://github.com/GitMaxer/lane1beta/commit/20f2dc82621209d46256be08538feada9a830685) · flat.sleep.v1 · 1191.7 s on CPU

| Condition | A /8 | Held A /4 | B /8 | Held B /4 | Both colors /8 | Silent onset | Immediate EOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| first | 8 | 4 | 0 | 0 | 4 | 0 | 0 |
| before | 6 | 2 | 3 | 2 | 2 | 0 | 0 |
| native | 6 | 2 | 3 | 3 | 3 | 0 | 0 |
| axis | 6 | 2 | 3 | 3 | 3 | 0 | 0 |
| replay | 4 | 1 | 6 | 3 | 3 | 0 | 0 |
| joint | 4 | 1 | 5 | 3 | 2 | 0 | 0 |
| quiet | 6 | 2 | 3 | 3 | 3 | 0 | 0 |
| quiet_joint | 4 | 1 | 5 | 3 | 2 | 0 | 0 |

### Which pre-sleep answers survived?

| Condition | Kept | Lost | Gained | STOP after wrong prefix | Mean raw L2 | Deployed L2 | Heldout deployed L2 | Common-axis L2 |
|---|---|---|---|---|---|---|---|---|
| native | 8 | 1 | 1 | 5 | 0.39716 | 0.39716 | 0.37513 | 0.39716 |
| axis | 8 | 1 | 1 | 5 | 0.39716 | 0.45051 | 0.38860 | 0.38751 |
| replay | 7 | 2 | 3 | 6 | 0.39716 | 0.39716 | 0.37513 | 0.39716 |
| joint | 7 | 2 | 2 | 7 | 0.39716 | 0.45051 | 0.38860 | 0.38751 |
| quiet | 8 | 1 | 1 | 5 | 0.39728 | 0.39728 | 0.35697 | 0.39728 |
| quiet_joint | 7 | 2 | 2 | 7 | 0.39728 | 0.44432 | 0.36607 | 0.38164 |

Distances use 16/16 joint onsets, including 8/8 heldout. The bank kept 80/112 eligible training reads. The direction spans 15.81% of within-group training variance. Its largest absolute dot product with a protected vector was 3.4e-09.

| Alternate wording | A /8 | B /8 | Pairs /8 | Immediate EOS | Wrong-prefix EOS | Silent onset |
|---|---|---|---|---|---|---|
| native_transfer | 1 | 2 | 0 | 5 | 8 | 0 |
| joint_transfer | 1 | 3 | 1 | 3 | 9 | 0 |

Uncompressed SHA-256 `c15d8c51b74efeab5adc96e3d18699ff21822d5e4c45f532e8d977037e506def`.

## B first, original design

[Raw log](ba.jsonl.gz) · [source](https://github.com/GitMaxer/lane1beta/commit/20f2dc82621209d46256be08538feada9a830685) · flat.sleep.v1 · 1090.4 s on CPU

| Condition | A /8 | Held A /4 | B /8 | Held B /4 | Both colors /8 | Silent onset | Immediate EOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| first | 0 | 0 | 8 | 4 | 4 | 0 | 0 |
| before | 5 | 4 | 5 | 2 | 3 | 0 | 1 |
| native | 5 | 4 | 5 | 2 | 3 | 0 | 1 |
| axis | 5 | 4 | 5 | 2 | 3 | 0 | 1 |
| replay | 4 | 2 | 3 | 1 | 0 | 0 | 0 |
| joint | 4 | 2 | 3 | 1 | 0 | 0 | 0 |
| quiet | 4 | 3 | 5 | 2 | 2 | 0 | 2 |
| quiet_joint | 3 | 2 | 4 | 2 | 0 | 0 | 0 |

### Which pre-sleep answers survived?

| Condition | Kept | Lost | Gained | STOP after wrong prefix | Mean raw L2 | Deployed L2 | Heldout deployed L2 | Common-axis L2 |
|---|---|---|---|---|---|---|---|---|
| native | 10 | 0 | 0 | 4 | 0.34155 | 0.34155 | 0.32576 | 0.34155 |
| axis | 10 | 0 | 0 | 4 | 0.34155 | 0.35896 | 0.33481 | 0.33991 |
| replay | 6 | 4 | 1 | 9 | 0.34155 | 0.34155 | 0.32576 | 0.34155 |
| joint | 6 | 4 | 1 | 9 | 0.34155 | 0.35896 | 0.33481 | 0.33991 |
| quiet | 9 | 1 | 0 | 4 | 0.44948 | 0.44948 | 0.44215 | 0.44948 |
| quiet_joint | 7 | 3 | 0 | 8 | 0.44948 | 0.46116 | 0.44674 | 0.44637 |

Distances use 16/16 joint onsets, including 8/8 heldout. The bank kept 64/111 eligible training reads. The direction spans 19.38% of within-group training variance. Its largest absolute dot product with a protected vector was 3.2e-09.

| Alternate wording | A /8 | B /8 | Pairs /8 | Immediate EOS | Wrong-prefix EOS | Silent onset |
|---|---|---|---|---|---|---|
| native_transfer | 4 | 2 | 2 | 4 | 5 | 0 |
| joint_transfer | 4 | 1 | 0 | 0 | 11 | 0 |

Uncompressed SHA-256 `2f78a56022e6713731f6093fa33cf0d1b71ae36dbdfe5f0a22c8020a0718306a`.

## A first, calibrated follow-up

[Raw log](anchored.jsonl.gz) · [source](https://github.com/GitMaxer/lane1beta/commit/d743bce635a007b2e3f7ebc323ccec16b9a37f44) · flat.sleep.v2 · 1495.4 s on CPU

| Condition | A /8 | Held A /4 | B /8 | Held B /4 | Both colors /8 | Silent onset | Immediate EOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| first | 8 | 4 | 0 | 0 | 4 | 0 | 0 |
| before | 6 | 2 | 3 | 2 | 2 | 0 | 0 |
| native | 6 | 2 | 3 | 3 | 3 | 0 | 0 |
| axis | 6 | 2 | 3 | 3 | 3 | 0 | 0 |
| replay | 6 | 2 | 7 | 4 | 5 | 0 | 0 |
| joint | 6 | 2 | 7 | 4 | 5 | 0 | 0 |
| ordinary | 6 | 2 | 3 | 3 | 3 | 0 | 0 |
| ordinary_joint | 6 | 2 | 7 | 4 | 5 | 0 | 0 |
| quiet | 6 | 2 | 3 | 3 | 3 | 0 | 0 |
| quiet_joint | 6 | 2 | 7 | 4 | 5 | 0 | 0 |

### Which pre-sleep answers survived?

| Condition | Kept | Lost | Gained | STOP after wrong prefix | Mean raw L2 | Deployed L2 | Heldout deployed L2 | Common-axis L2 |
|---|---|---|---|---|---|---|---|---|
| native | 8 | 1 | 1 | 5 | 0.39716 | 0.39716 | 0.37513 | 0.39716 |
| axis | 8 | 1 | 1 | 5 | 0.39716 | 0.39226 | 0.37174 | 0.39084 |
| replay | 9 | 0 | 4 | 3 | 0.39716 | 0.39716 | 0.37513 | 0.39716 |
| joint | 9 | 0 | 4 | 3 | 0.39716 | 0.39226 | 0.37174 | 0.39084 |
| ordinary | 8 | 1 | 1 | 5 | 0.39728 | 0.39728 | 0.35697 | 0.39728 |
| ordinary_joint | 9 | 0 | 4 | 3 | 0.39728 | 0.39104 | 0.35169 | 0.38951 |
| quiet | 8 | 1 | 1 | 5 | 0.39728 | 0.39728 | 0.35697 | 0.39728 |
| quiet_joint | 9 | 0 | 4 | 3 | 0.39728 | 0.39104 | 0.35169 | 0.38951 |

Distances use 16/16 joint onsets, including 8/8 heldout. The bank kept 80/112 eligible training reads. The direction spans 6.68% of within-group training variance. Its largest absolute dot product with a protected vector was 4.1e-09.

| Alternate wording | A /8 | B /8 | Pairs /8 | Immediate EOS | Wrong-prefix EOS | Silent onset |
|---|---|---|---|---|---|---|
| native_transfer | 1 | 2 | 0 | 5 | 8 | 0 |
| joint_transfer | 3 | 3 | 1 | 0 | 10 | 0 |

There were 16/16 eventful calibration positions at an extra 118 physical ticks, with rollback. Tagged replay recorded 50 events, 3251 transfers, applied L1 3.575660. Locator status counts were `{"legacy_or_missing": 50}`.

| Condition | Protected / eventful | Step fraction after cap | Move / cap | Fit loss before | FP64 proposal | Installed loss | Min slack |
|---|---|---|---|---|---|---|---|
| replay | 12/16 | 1.0 | 7.3218 / 7.3218 | 255.38892 | 34.24840 | 70.07457 | 0.83950 |
| joint | 12/16 | 1.0 | 7.3218 / 7.3218 | 255.39659 | 34.68037 | 70.38148 | 0.83805 |
| ordinary_joint | 12/16 | 1.0 | 7.3218 / 7.3218 | 255.39659 | 34.68037 | 70.38148 | 0.83805 |
| quiet_joint | 12/16 | 1.0 | 7.3218 / 7.3218 | 255.39659 | 34.68037 | 70.38148 | 0.83805 |

| Boundary | Tick | Phase | ATP | Zonal Ado | ACh | Load |
|---|---|---|---|---|---|---|
| baseline | 600 | awake | 0.89603 | 0.19667 | 0.72056 | 0.29951 |
| sleep fork | 2599 | nrem | 0.82256 | 0.31032 | 0.39990 | 0.57993 |
| sleep update | 2600 | rem | 0.82254 | 0.31033 | 0.39990 | 0.50736 |
| sleep end | 3600 | awake | 0.80899 | 0.32730 | 0.76022 | 0.35409 |
| wake fork | 2599 | awake | 0.76101 | 0.41197 | 0.74637 | 0.57967 |
| wake update | 2600 | awake | 0.76100 | 0.41198 | 0.74631 | 0.20364 |
| wake end | 3600 | awake | 0.72177 | 0.46351 | 0.67729 | 0.25965 |

Uncompressed SHA-256 `58467c0288d207af482f3d9f67e48ddb2c032d098f7329aab5086ddea81669d7`.

## B first, calibrated reversal

[Raw log](anchored-ba.jsonl.gz) · [source](https://github.com/GitMaxer/lane1beta/commit/d743bce635a007b2e3f7ebc323ccec16b9a37f44) · flat.sleep.v2 · 1501.6 s on CPU

| Condition | A /8 | Held A /4 | B /8 | Held B /4 | Both colors /8 | Silent onset | Immediate EOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| first | 0 | 0 | 8 | 4 | 4 | 0 | 0 |
| before | 5 | 4 | 5 | 2 | 3 | 0 | 1 |
| native | 5 | 4 | 5 | 2 | 3 | 0 | 1 |
| axis | 5 | 4 | 5 | 2 | 3 | 0 | 1 |
| replay | 6 | 2 | 6 | 2 | 4 | 0 | 0 |
| joint | 6 | 2 | 6 | 2 | 4 | 0 | 0 |
| ordinary | 4 | 3 | 5 | 2 | 2 | 0 | 2 |
| ordinary_joint | 4 | 2 | 6 | 2 | 3 | 0 | 0 |
| quiet | 4 | 3 | 5 | 2 | 2 | 0 | 2 |
| quiet_joint | 4 | 2 | 6 | 2 | 3 | 0 | 0 |

### Which pre-sleep answers survived?

| Condition | Kept | Lost | Gained | STOP after wrong prefix | Mean raw L2 | Deployed L2 | Heldout deployed L2 | Common-axis L2 |
|---|---|---|---|---|---|---|---|---|
| native | 10 | 0 | 0 | 4 | 0.34155 | 0.34155 | 0.32576 | 0.34155 |
| axis | 10 | 0 | 0 | 4 | 0.34155 | 0.33542 | 0.32312 | 0.33240 |
| replay | 8 | 2 | 4 | 4 | 0.34155 | 0.34155 | 0.32576 | 0.34155 |
| joint | 8 | 2 | 4 | 4 | 0.34155 | 0.33542 | 0.32312 | 0.33240 |
| ordinary | 9 | 1 | 0 | 4 | 0.44948 | 0.44948 | 0.44215 | 0.44948 |
| ordinary_joint | 8 | 2 | 2 | 5 | 0.44948 | 0.43940 | 0.43565 | 0.43704 |
| quiet | 9 | 1 | 0 | 4 | 0.44948 | 0.44948 | 0.44215 | 0.44948 |
| quiet_joint | 8 | 2 | 2 | 5 | 0.44948 | 0.43940 | 0.43565 | 0.43704 |

Distances use 16/16 joint onsets, including 8/8 heldout. The bank kept 64/111 eligible training reads. The direction spans 9.43% of within-group training variance. Its largest absolute dot product with a protected vector was 3.7e-09.

| Alternate wording | A /8 | B /8 | Pairs /8 | Immediate EOS | Wrong-prefix EOS | Silent onset |
|---|---|---|---|---|---|---|
| native_transfer | 4 | 2 | 2 | 4 | 5 | 0 |
| joint_transfer | 4 | 1 | 1 | 0 | 11 | 0 |

There were 16/16 eventful calibration positions at an extra 148 physical ticks, with rollback. Tagged replay recorded 50 events, 950 transfers, applied L1 1.231543. Locator status counts were `{"legacy_or_missing": 50}`.

| Condition | Protected / eventful | Step fraction after cap | Move / cap | Fit loss before | FP64 proposal | Installed loss | Min slack |
|---|---|---|---|---|---|---|---|
| replay | 12/16 | 1.0 | 7.4727 / 7.4727 | 216.41154 | 22.09493 | 46.68807 | 1.00926 |
| joint | 12/16 | 1.0 | 7.4727 / 7.4727 | 216.47131 | 22.26137 | 46.91235 | 1.00851 |
| ordinary_joint | 12/16 | 1.0 | 7.4727 / 7.4727 | 216.47131 | 22.26137 | 46.91235 | 1.00851 |
| quiet_joint | 12/16 | 1.0 | 7.4727 / 7.4727 | 216.47131 | 22.26137 | 46.91235 | 1.00851 |

| Boundary | Tick | Phase | ATP | Zonal Ado | ACh | Load |
|---|---|---|---|---|---|---|
| baseline | 600 | awake | 0.89639 | 0.19602 | 0.71983 | 0.39483 |
| sleep fork | 2599 | nrem | 0.82209 | 0.31119 | 0.39990 | 0.58424 |
| sleep update | 2600 | rem | 0.82211 | 0.31115 | 0.39990 | 0.32227 |
| sleep end | 3600 | awake | 0.80790 | 0.32912 | 0.76347 | 0.33092 |
| wake fork | 2599 | awake | 0.76096 | 0.41223 | 0.74778 | 0.28989 |
| wake update | 2600 | awake | 0.76094 | 0.41225 | 0.74769 | 0.28782 |
| wake end | 3600 | awake | 0.72027 | 0.46583 | 0.68016 | 0.28903 |

Uncompressed SHA-256 `f97edb4531d6f46cf0010d60560977776f850ec8cd4ff52a1b5afbee88fbfd0a`.

## Reproduce the tables and inspect the free answers

Each compressed file contains the full public measurement journal with
free answers, ranks, frame and clock receipts, replay budgets, source hashes,
and a verified rollback. The log does not contain model weights or raw
neuronal vectors. The reader can check consistency and recompute scores
but cannot refit a missing feature bank or reproduce physical state from
a hash. Paths below are relative to the repository root.

```bash
for log in reports/research/native_sleep_stability/*.jsonl.gz; do
  python -m tools.probes.continual.sleep_audit --table "$log"
done
python -m tools.probes.continual.sleep_audit reports/research/native_sleep_stability/ab.jsonl.gz
```

For each condition inspect `free.row.observed_output`, `decision_ids`,
`full_rank`, `raw_sha256` and `distance`. See `memory.selected` for the
admitted training ticks. The native receipts are in `wake.sleep.gate`,
`wake.sleep.sws` and `wake.sleep.swr_skipped_reason`. The external intervention
and its timing are in `wake.change`. A v1 `loss_after` only describes an
uncapped proposal. It cannot certify the installed loss.
