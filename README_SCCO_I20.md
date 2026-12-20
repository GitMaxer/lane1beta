# Ziwago SCCO I-20 — Functional Memory Localization

Research-only continuation of I-19. No pre-existing production modules changed.
Question: does acquired cortical parameter memory improve the tested task,
or is the native output matrix exploiting already informative dynamics?

## Protocol

Three new reduced real-host seeds 3607, 3719, 3821, 3 x 64 neurons, 12 ticks per
cue, same three-class synthetic cue generator as I-19. Each seed has 48 native
supervised training cues, 24 separate diagnostic-fit cues, 36 final test cues.
Native training uses `life.present(..., plastic_override=True)` followed by
`SpikingLanguageLoop.learn`. Centered basal, fast rise, gain calibration from I-06.
Criticality control disabled. No sleep, no SCCO takeover, no extra operational head.

`memory_localization.py` explicitly captures eight parameter groups: FF, FB,
REC (slow, fast, and masks), dendritic weights/alpha/gates/cascade, inhibitory
weights, original synaptic Mesh zonal and recurrent weights, two temporal decoder
projections, final token projector. The name REC here means recurrent synapses,
not the SCCO real-experience controller. Shape/dtype/finiteness and group identity
validated before copying. The module is not a full checkpoint, and a transplant
is an experimental counterfactual, not a safe production training operation.

`run_localization_20.py` captures fresh and learned complete runtime snapshots,
then conducts 15 interventions per seed. All trained-origin branches start
from the exact same learned state and RNG, replace selected tensors with initial
values, and run the same 36 held-out cues with native inference. Fresh-origin
branches start from the initial state, transplant learned parameters, and use
the same held-out cues. Every evaluation restores and recursively checks the
exported runtime. No evaluation samples are used for native training. Only the
named tensors are reset; all other state, e.g. homeostatic excitability, router
state, transient synaptic and physiological dynamics, remains from the branch
origin. This is not an exhaustive attribution, nor an independent biological
causal decomposition. NLL and accuracy can disagree. The three seeds are not
sufficient for strong population-level statistical inference.

Diagnostic probes: raw temporal arrays of zonal spikes, native Mesh frames,
516-dimensional native encoder features. Fit a separate regularized linear
head on the 24 unused cue instances, standardization fitted only there, then
score on the 36 held-out cues. Separate fit and test sequences start at the same
branch origin. These probes are diagnostic only and never choose native action.

`run_state_20.py` repeats the deterministic training on the same seeds and
samples, and tests three additional cases: fresh state + learned non-head
parameters, trained state + initial non-head parameters, warm untrained state +
initial parameters. Warm control is exposed to the same 48 input cues without
native learning. All eight captured parameter groups remain bitwise unchanged
in this control. Native inference uses within-dwell route locking, unlike native
training, so warm control cannot isolate routing from training. This is an
additional paired control, not an independent replication on new examples.

## Main results

108 final cue instances per condition (36 per seed). Fully learned native head:
70/108 (64.81%), mean NLL 1.02495. Reset final projector: 51/108 (47.22%),
NLL 1.09847, approximately log(3). Reset all seven other groups simultaneously:
72/108 (66.67%), NLL 1.02736. Reset REC increases NLL by 0.00673 on average,
positive on all three seeds. Reset original Mesh changes no individual answer
and mean NLL by 5.52e-6. Initial FF/FB/REC/dendrite/inhibition interventions do
alter cortical event streams and can change individual outputs; their mean
functional effects are small and not all positive. This does not show that they
are dispensable for other tasks or for training.

Fresh state native projector: 29/108; transplant learned final projector:
46/108; transplant encoder and projector: 46/108; transplant all eight learned
banks: 47/108. Thus the learned projector is not sufficient to reproduce the
trained-state performance at a cold origin.

Diagnostic accuracy (zonal / Mesh / encoded):
- Fresh + initial parameters: 35.19 / 50.00 / 50.93 percent.
- Fresh + learned non-head: 44.44 / 40.74 / 56.48 percent.
- Trained origin + initial non-head: 51.85 / 69.44 / 78.70 percent.
- Trained origin + learned non-head: 50.93 / 84.26 / 86.11 percent.
- Warm untrained + initial: 75.00 / 74.07 / 72.22 percent.

These show a substantial state-conditioned contribution to decodability and a
conditional benefit of learned parameters on trained-origin Mesh and encoded
probes. Merely transferring learned banks to a cold state does not preserve that
benefit. Warm untrained exposure produces substantial improvement even without
changes in the eight recorded parameter banks. No claim that all underlying
variables are untrained or that a specific physiological state caused the gain.
In particular, this is a synthetic cue task, not natural-language prediction.

Physical/executed model ticks: primary 1,728 training + 21,168 rolled-back
evaluation; supplementary 1,728 repeated training + 1,728 warm exposure +
6,480 rolled-back evaluation = 32,832 total (5,184 training/exposure, 27,648
virtual evaluation). 69 evaluation sequences including probe-fit sequences,
all exact exported-state restoration checks passed. Awake count is measured at
end of each dwell, not a recorded per-tick phase trace. No GPU scale or throughput
claim; snapshot/diagnostic-head computation is not included in the tick count.

## Reproduction

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_localization_20.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_state_20.py
```

154 tests passed (4 new). Existing CPU test import placeholder for missing
PyArrow is not for production corpus access. See results/localization_20.json,
results/state_20.json and results/summary_20.json. Original I-19 files preserved.

## Next

I-21 should test a fixed reservoir/head-only training control with identical
routing, local unsupervised-only training, and separate controlled interventions
on excitability, chemical availability and transient synaptic state. Compare
next-event prediction with a fixed native head and matched base/SEM budgets.
Only after finding stable and transferable acquired tissue contributions should
we consolidate them via LSC/REC/FEC. No claim of full language integration.
