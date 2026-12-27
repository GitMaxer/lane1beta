# Wave39 — local physical clock transactions and fatigue-counter precision

Base `b61426432de6c59a54c5c2c787018db81c063d2b`; CPU controlled
fixtures only. Native default FP32 chemistry constants, physical
duration, learning rule, anatomy and weights unchanged. No G3,
GPU, Kaggle or running pilot access.

## Reproduced defects and conservative repairs

### Later phase-boundary clock progress and rollback

Wave38 preflight checked the first known positive phase dwell gap.
A new later gap could still become unrepresentable after a valid prior
substep. Actual baseline: absolute time 1e15, initial requested NREM,
NREM minimum .5ms, REM dwell 1e-10ms, integration maximum .5ms,
advance 1ms. It emitted NREM→REM and REM→awake both at t+0.5
despite the positive REM interval, then committed the tick.

Every positive substep now checks actual absolute time, relative
phase dwell and remaining budget progress *before integration*.
The first known gap also checks the dwell clock; an expired restored
REM is still reconciled without inventing time. On a multistep
advance or expired-REM reconciliation, retain a small native-owner
undo: original zonal tensors/last_inputs by reference (the integrator
replaces these tensors, never mutates them in place), scalar ChemState
values, original phase/clock/tick/awake counters, VLPO, original
phase-event list identity and append-tail length. Exceptions within
the native integration loop/phase check/final bundle restore those
local owner values and references and remove only newly appended
phase events. The later-gap regression verifies exact complete telemetry
and object identity restoration.

Ordinary single-substep calls retain their no-snapshot hot path;
their known clock progress is preflighted. This is not a claim that
unrelated owners, foreign callbacks mutating prior values in place,
whole-integrated application transitions, or process interruptions
are transactionally rolled back. Scope is the actual native owner
operations and their documented append/replace semantics.

Cumulative subtractive remainder may invent a phantom final step:
baseline dt=1ms with custom integration maximum .1ms can call
integrator 11 times. A compensated relative elapsed sum is maintained
only for the multistep path; when that sum has reached the admitted
duration exactly, the leftover due solely to repeated subtraction
does not consume another physical interval. The corresponding
regression now has ten substeps and exact summed 1ms. Any final
absolute rounding overshoot is limited to the admitted end *before*
recording its transition. A genuine positive gap that cannot advance
still rejects and restores; this is not event interpolation or a
snap-to-nearest policy for unrepresentable phases.

### Reward and explicit sleep request admission

Actual baseline mutant cfg.ne_tau=0 still consumed reward(1):
DA-phasic=.05 and ledger count1, even though future advance refused
the configuration. Explicit request_sleep with NaN ACh raised its
bundle error *after* entering NREM and appending an event.
Reward and sleep request now run the same read-only configuration
and owned-state admission before commit. Sleep request also restores
phase/awake/dwell and truncates its appended tail if the final
bundle unexpectedly raises. Valid asleep reward behavior is not
forbidden.

One older Wave37 test fixture was **reordered only**: request
sleep while its config is valid, then assign invalid NREM ACh
tau, then test advance rejection and unchanged tick/pools. Before
Wave39, the invalid request was accepted; now that operation is
independently covered by an explicit rejection regression. The
older advance gate and its assertions are unchanged.

### Physical fatigue clock has a precision floor, not the
same dtype contract as concentration

Actual baseline direct VolumeTransmission with continuous unit
spikes and no Ca/ejection:
- BF16, 300×1ms calls → reported elapsed 256 ms.
- FP16, 2100×1ms calls → reported elapsed 2048 ms.

This is saturation of repeatedly adding 1 below the floating-point
clock spacing, not a threshold/ejection policy. A real behavioral
consequence in the same BF16 toy fixture: after 1000 no-Ca spikes,
then Ca=1/spike=1, baseline stale duration 256 produced first
ejection-off step 6 with eCB=.114746; corrected duration 1000
produced first-off step 14 with eCB=.26953125. This is a fixed
direct volume fixture, not evidence from G3.

Store only the elapsed fatigue counter at **minimum FP32** for
FP16/BF16 inputs (preserve an already wider FP64 timer across later
FP32/half input). Other concentration and ejection dtype and source
or receptor equations are unchanged. Compute the existing ejection
decay factor in counter precision when its dtype is wider. Current
only native consumer is the timer's own threshold/ejection update;
no downstream dtype equality contract exists. Existing FP32/64
ordinary trajectory remains exact. A formerly quantized persisted
half counter can be promoted but its already lost elapsed intervals
cannot be reconstructed.

Even FP32 can stall at 2^24 consecutive 1ms increments (about 4.66h
of uninterrupted active time without ejection). A still-unrepresentable
active increment is rejected before committing any candidate field/
batch expansion. CPU uses its **already validated** counter maximum,
a conservative two-spacing bound, to certify ordinary positive
increments without extra scan, otherwise verifies actual progress.
Packed CUDA adds a predicate to its existing host result, no new
host synchronization; not GPU tested. The choice of FP64 for
ultra-long elapsed intervals is an explicit input/state precision
choice, not a replacement of default native concentration precision.

## Evidence

Exact base: all 11 new test cases fail. Patched: 11/11 pass.
Broad union 341 passed, 2 CUDA skipped and 6 subtests pass
(native v20 physiology, integrated H2S, volume timing, prior
Wave30–38 chemistry and restore migration); after final CPU bound
work reduction, targeted union 82 passed, 2 CUDA skipped.

Independent 240 normal mixed-duration (0.1/1/10/100ms) 16-zone
physiology/reward/sleep + extended chemistry trajectories complete
telemetry/state byte-identical:
`92220ed2e23b19a0b2b2991b8cfc98ec8dc1ededbac28aae6ae004b1a994bbd6`.

Independent default FP32 and FP64 volume: 288 steps across batch1/2,
width35/16384, quiet/emitting Ca, 0.1/1/10/201ms, CPU and simulated
packed dispatch: all five fields exactly equal. No claim of identical
half/BF16 elapsed state (intentional repair described above).

CPU isolated 16-zone advance, 8 alternating reps x100 calls:
1ms ordinary median 201.413→241.199us, 100ms multistep
1039.852→1111.899us. Checks and undo have cost.
CPU isolated N=16384 volume, 10 alternating reps x100 calls after
20 warm-ups, final version quiet .59245→.67232ms,
emitting 1.04286→.98102ms. Earlier direct-scan candidate measured
quiet .66624→.73938ms and emitting .82452→.92414ms.
Shared machine timing variable, no dependable end-to-end speedup
or CUDA claim. Elapsed counter adds two bytes per element for
half/BF16 vs previous half state (32KiB at n=16384).

## Further research only: separate physical precision and event guards

The IEEE clock spacing relation is not a biological parameter.
For a required elapsed increment dt_min and maximum accumulated
elapsed duration T, conservatively choose an accumulator precision
whose spacing at T is substantially smaller than dt_min; report
actual per-zone increment/ULP ratio. The BF16/FP16 clock plateau
witnesses justify retaining high-precision state accumulators separate
from the receptor concentration working dtype. A wide accumulator
does not make the entire nonlinear organism numerically exact.

Primary research:
- [Micikevicius et al., Mixed Precision Training, ICLR 2018](https://arxiv.org/abs/1710.03740):
  separate wide accumulators for small changes and narrow computation
  to avoid silently erased updates. This is numerical precedent, not
  a biological theory or a performance claim for this timer.
- [Zero-crossing location and detection algorithms for hybrid system simulation](https://www.sciencedirect.com/science/article/pii/S1474667016402296):
  repeated, masked and closely spaced events are distinct numerical
  hazards in hybrid dynamics. The present guard prevents unrepresentable
  positive phase crossings; it is not a new event-localization solver.
- [Enclosing the behavior of a hybrid automaton up to and beyond a Zeno point](https://www.sciencedirect.com/science/article/pii/S1751570X15000606):
  closely spaced mode events require explicit semantics and numerical
  admission. No universal finite-time event localization follows
  from simple threshold evaluation.

For future controlled native research: compare compensated physical
time coordinates, deterministic guard-time localization and explicit
per-accumulator resolution budgets under identical prior observed
loads. Measure phase chronology/event count, per-zone fatigue/2AG
trajectories and exact rollback alongside wall cost. Keep one physical
owner tick for the admitted interval, not extra spike/learning ticks
during trial event localization. Do not mix the offline low-precision
counter correction with an unproved fatigue/ejection law, H2S
activation, geometry change or altered sleep-state thresholds.
