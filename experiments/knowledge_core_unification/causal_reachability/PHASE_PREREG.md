# RFC23-S1 — event/phase-selective read-only actuator ablation

Separate, prospective follow-up to completed primary RFC23 run 52652598023,
artifact 18200435909 SHA256 40afda3051b1667ed5a0b0899494541b14ee731d4ce645891de41adb4e1a8bd5.
Primary negative semantic qualification remains unchanged. Actual primary
grid: 0/96 one-tick and 96/96 three-tick pulses changed Mesh, all first
changes tick 2; 0/192 altered zonal spikes. Four FIT owners' OFF patterns:
0,64,0,0,64,0 spikes; first tick recurrent source -2 at all 32 cells,
second tick zonal source at all 32 cells. This motivates timing, not
retrospective tuning of primary gate or claim of generalized neural cause.

New seeds [2361,2363,2369,2371], no overlap with primary or RFC22.
Same engineered CPU MoE, matched six-tick clock, input bounds, exact
exported owner/RNG restore and OFF repeat. 4 signed orthogonal directions
(8 signed choices) x [.12,.30] amplitude = 16 cases per owner. Each case
tests five programs: one pulse at tick 1, 2, or 3 (equal dose/cost);
three-tick contiguous pulse; and a genuine online single pulse selected
by a pre-tick read of actual pyramidal refractory state. Rule: in first
3 ticks, fire once at the first pre-tick where >=95% of pyramidal neurons
have refr<=0; otherwise abstain. No peek at future spike or Mesh, no
adaptive amplitude, no mutation or learned source/target. Last tick
fixed protected stimulus. Budget 4*(2+16*5)=328 observed arms,
1968 measured ticks plus warmup. No CAL/HOLD re-use; no policy trained.

Independent whole-tape gate: all 64 cases must have nonzero three-tick
Mesh response (first five RMS >1e-6); actual online pulse fired once
in first 3; online and fixed tick2 responses match long pulse's entire
six-tick Mesh within max abs 1e-6; phase1 and phase3 silent within same
threshold; online last-tick drift vs OFF <=.10, local energy deficit
vs OFF <=.05, source-independent distinct owner anchors and no OFF
physical near match <=1e-8 across owners; exact input and rollback.
These intentionally strict requirements qualify only this small fixture's
phase-sparse equivalence, not semantic operator, learned source, ATP
saving, G3, or runtime promotion. Report all mismatches/abstentions,
independent evidence SHA and actual per-case squared input cost.
The known theoretical cost ratio when firing once vs triple is 1/3;
measure equivalent Mesh rather than assuming it. If case failure,
report fractional coverage without weakening preregistration.
