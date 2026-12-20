# Ziwago SCCO I-21 — State-Coupled Intelligence

Research-only continuation of I-20. No pre-existing production modules changed.
No extra operational decoder or change of physiology equations. The goal is to
separate local learning, readout learning and selected transient state variables.

## Protocol

`run_state_coupled_21.py`: three new seeds 3907, 4001, 4111, reduced 3 x 64 CPU
host, I-06 centered basal / fast rise / gain calibration, criticality controller
disabled, 12 ticks per cue. Synthetic three-class noisy disjoint input supports
from the I-14 generator with fresh seeds. Per mode 48 training/exposure cues,
24 independent probe-fit cues, 36 final test cues. Each of four training modes
starts from the same full initial runtime and RNG. Forced route membership
[0,1,2] in all training and evaluation calls. Routing weights remain dynamic;
identical membership does not imply identical gates. No sleep requested.

- exposure: no native plasticity and no readout updates;
- head_only: same exposure, exact native projector update from committed
  features and target; no encoder, apical or Mesh learning call;
- local_only: native plastic tick rules (including other host local learners),
  no supervised decoder learn call;
- joint: native plastic ticks and supervised `SpikingLanguageLoop.learn`.

The head-only rule is independently tested against the native projector update
on the same feature vector. It does not duplicate a second operational decoder.
Compare the eight captured I-20 parameter groups and native predictions. Fit
separate diagnostic linear classifiers on the 24 unused cue instances, using
train-only mean/standard deviation, regularization as in I-20, evaluate on 36
other instances. Diagnostics never drive host decisions.

`state_coupling.py`: explicit named partial dynamic state banks: pyramidal
excitability (theta, theta_base, r_ip, ip_gain), membrane (v_s, v_d, v_a, refr),
calcium (pyramidal ca and previous_ca), chemistry resources (zone ATP/ADO),
FF/FB/recurrent synaptic traces (u_syn, z_pre, z_post, eligibility). Reset each
bank or all five to the fresh values in the joint-trained state. Keep physical
clock, remaining variables, acquired weight banks and native decoder unchanged
at intervention origin. Each sequence runs with plasticity closed, then restores
and checks the full exported runtime. A partial transplant need not be a
physiologically reachable state, and resetting resources is a virtual diagnostic,
not a proposed real recovery method. No claim that these named variables cover
all dynamical state; altered behavior can be due to interactions. End-of-dwell
awake checks are not a per-tick phase trace.

## Temporal task

`run_temporal_21.py`: two further seeds 4201, 4303. Continuous sequence of
84 two-cue windows, 12 ticks per cue, identical second cue. Target is a fixed
permutation of the first class; target is never supplied to host. This is a
synthetic future-label task, not natural language or proof of autonomous future
planning. First 24 windows for unlabeled SEM growth, next 24 for probe fitting,
final 36 for scoring. Host has native learning disabled. Fixed BSSC and adaptive
SEM use identical 52 base ports (64 total, 8 first-level and 4 second-level
reserved SEM ports). Conductance 3 and release power .25 from earlier releases;
not tuned on these test windows. Both replay the same real zone events and
chemistry. Freeze SEM before fitting; verify base frames and final graph digest.
Compare last-cue-only and full-prefix raw temporal probes. These are diagnostic
heads, not native action selection. Targets are balanced by construction.
`replay_temporal_21.py` verifies each saved frame and graph from the raw records.

## Reproduction

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_state_coupled_21.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_temporal_21.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python replay_temporal_21.py
python summarize_21.py
```

158 tests passed (4 new). PyArrow absence handled by the existing test-only
import placeholder, not a production dependency substitute. Source remains
research code; no new native control-path changes. Results in `results/`.

## Results

Native recognition across three seeds (108 test cues per condition): exposure
36/108, head-only 82/108, local-only 37/108, joint 76/108. NLL respectively
1.098646, 1.046299, 1.098634, 1.023509. Thus the head-only control wins by
accuracy, joint training by average NLL; neither establishes general superiority.
Exposure and head-only have identical zonal arrays, Mesh arrays and encoded
features on all three seeds. All seven non-head parameter groups unchanged in
both conditions; local-only changes FF/FB/REC/dendrite/inhibition, not Mesh or
encoder or head. Diagnostic Mesh accuracy respectively 85/108, 85/108, 86/108,
80/108; encoded accuracy 94/108, 94/108, 88/108, 87/108. Hence local parameter
learning is not necessary for high probe accuracy on this restricted task.

From the joint origin: fresh excitability 76/108, delta NLL -0.000025;
fresh membrane 84/108, -0.006612; fresh calcium 74/108, +0.010856;
fresh resources 73/108, +0.017027; fresh synaptic traces 80/108, -0.007386;
all five named banks reset 70/108, +0.024592. The calcium, resource and combined
resets increase NLL on all three seeds; trace reset decreases NLL on all three.
These are effects of partial artificial initial-state interventions, not a
proof that chemistry stores task labels or that lowering ATP is beneficial.
No observed gain requires treating a freshly initialized state as reachable
by natural physiology. Other state variables are intentionally left intact.

Temporal task (72 final windows): last cue/full prefix: zones 37/64 correct
out of 72 respectively (51.39/88.89%); native Mesh 36/43 (50.00/59.72%);
fixed52 33/48 (45.83/66.67%); SEM 32/47 (44.44/65.28%). SEM emits 58 final-test
events, 11 during the last-cue portion. No accuracy advantage over matched
base BSSC. The target is a deterministic synthetic mapping, not a physically
observed future token. SEM frozen before probe fitting. 8,064 binary frames
and both graph digests exactly reproduced from stored host events/chemistry.

6,912 training/exposure ticks, 21,600 virtual intervention/probe ticks,
4,032 temporal host ticks: 32,544 total executed host ticks. 60/60 exact
exported-runtime restores after recognition diagnostics. All recorded dwell
endpoints awake (including 168 temporal endpoints). No inference speed or
physiological energy accounting claim. There are only five reduced organisms
with separate seeds across the two tasks, not five replicates of each task.

## Next

I-22 should investigate state-conditioned *retention* across delay, sleep, and
context changes. Compare a frozen native projector with a separately calibrated
readout while keeping training-only fitting and matched sensory history. Test
whether bounded receptor adaptation or SEM can preserve relevant past context
under an identical common suffix and changing chemistry. Include full-history
and shuffled-history controls, and measure NLL as well as accuracy. Do not
replace the operational decoder or promote structural consolidation until
functional usefulness is demonstrated on independent tasks.
