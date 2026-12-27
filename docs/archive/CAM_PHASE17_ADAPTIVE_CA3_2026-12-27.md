# CAM Phase XVII — target-blind adaptive native CA3 transient retrieval

**Experimental evaluation-only controls.** No G3, live memory migration,
new neural weights, production activation or main change. Phase II
found early native CA3 reads sometimes substantially better than final
settling, and severe high-load interference. Here the read choice is
made per actual query using only the observed internal trajectory.
This does not replace the stable native address/pattern representation.

## A. Adaptive rule

Let a_0=q and a_t follow the existing exact CA3 recurrence:

```
a_t = tanh(2 W_auto a_(t-1) + .35 W_seq a_(t-1) + 2 W_assoc q + g q).
```

At each t≥1 compute nine target-blind observations: t/T, n_stored/n_CA3,
cue sign agreement, mean |a_t|, signed cue alignment,
sign flip fraction from the previous iterate, RMS state change,
load×iteration fraction and load×amplitude. Fit standardization
and a ridge-regression coefficient vector to **TRAIN known-pattern**
bit accuracy at every actual candidate iteration. Labels are only used
in detached fitting. The live read does not see a stored bank lookup,
target bits, unknown-vs-known label, token target, logit, or outcome.

Use DEV only to choose the global fixed fallback and ridge/advantage
threshold among four ridge × four threshold candidates. With predicted
score s_t, choose argmax s_t only when s_best−s_fixed exceeds
the selected threshold; otherwise choose the fixed read. All
coefficients immutable and finite, inference sees only the nine
source observations. The DEV cell-specific best fixed read (separate
load/noise/overlap cell) is a strong diagnostic baseline rather than
a live adaptive rule requiring the true corruption parameter.

A guarded explicit target-blind scope observes the existing exact
CA3 trajectory in detached form, then calls the native CA3 read at
the selected actual iteration. Only the exact owner of the
disposable scoped standalone fixture or native read-only Flat can
run it; fixed and adaptive control scopes cannot be stacked.
The ordinary native recurrence and default metric shape remain
unchanged when inactive. The controlled call is limited to one
CPU query and a native nominal window of at most 32 iterations.
The selected state is not merely returned by an external decoder.
It is produced by the actual native recurrence and verified bitwise
against the observed candidate in the isolated capacity experiment.
The native metrics describe the selected actual read. The diagnostic
trajectory and real selected read both compute, so no speedup is
claimed. No fake physical ticks, target injection or weight edits.

## B. Independent owner study

Actual native `ca3_store` and `ca3_retrieve` on independent synthetic
64-bit balanced banks. Loads 8/16/32, noise .10/.20/.30, requested
bipolar overlap 0/.30, 18 cells; each has 8 unknown patterns.
TRAIN seeds 11/23/37 (54 owner/cell fixtures), DEV 41/67 (36),
TEST 71/83/97 (54). Exact known/unknown underlying pattern identities
checked disjoint across splits. Within split repeated noise variants
are paired observations, not independent samples. 7,056 TRAIN
candidate rows; no TEST observation participates in fit or model
selection. Fixed-global and fixed-cell rules fit DEV known labels.

The calibration chose fixed fallback step 1, ridge 1.0, advantage .05.
DEV global fixed 34,284/43,008 correct bits; adaptive 34,342/43,008.
The threshold for the *separate* nearest-bank admission diagnostic
is .95; native CA3 has no no-match return and never uses this bank
lookup to select its read. The raw cue baseline includes exactly
the corrupted input and is not a native retrieval result.

### Native test results

1,008 known patterns (64,512 bits), 432 unknown queries in 54 actual
TEST fixtures. Each adaptive, fixed-global and fixed-cell arm
executed 1,440 actual native one-query calls, all bitwise selected
output parity and owner weight/clock/RNG preservation verified.
Nominal calls actual batched native final state. Receipt-only
rule-recheck independently recalculates scores and selected indices
from the actual recorded feature rows.

| Arm | Correct bits % | Exact known /1008 | Unknown false admission /432 | Known unique correct admitted |
| --- | ---: | ---: | ---: | ---: |
| Raw cue | 80.2083 | 0 | 0 | 0 |
| Native nominal | 71.5867 | 39 | 49 | 56 |
| Global fixed DEV step 1 | 79.2597 | 49 | 2 | 103 |
| Cell-specific DEV fixed | 79.2380 | 49 | 1 | 102 |
| Adaptive | 79.3263 | 51 | 2 | 104 |

Adaptive vs fixed global: **+43/64,512 bits (+0.0667 percentage
points)**, +2 exact patterns and +1 unique-correct admission,
same unknown false admission. 11 cell/seed wins, 37 ties, 6 losses.
Each seed aggregate is marginally positive vs global fixed
(71: +.0512 pp, 83: +.1163 pp, 97: +.0326 pp); no broad
statistical-superiority claim. Mean selected step 1.1556 versus
global fixed 1. A longer internal step is chosen at 47/1008 known
and 120/432 unknown cues, with corresponding distinct binary
outputs. Unknown step changes are an exploratory signal, not a
validated no-match detector.

| Load | Cue | Nominal | Fixed global | Adaptive |
| --- | ---: | ---: | ---: | ---: |
| 8 | .802083 | .814019 | .896810 | .895942 |
| 16 | .802083 | .723470 | .827040 | .826714 |
| 32 | .802083 | .687527 | .749322 | .750868 |

Adaptive's small macro gain is concentrated in high load; cue
preservation is still better in the high-load cells and aggregated
over these load-weighted queries. A future confidence-backed
abstention/preservation experiment is justified, not a policy that
always completes a cue or assumes every output is a stored fact.

## C. Actual small Flat language check

Three seeds, previous four old native supervised families and
unchanged native training, six previous model-unseen fork families
(12 prompts per seed), three read arms nominal, global fixed
and adaptive. Exact native owner restored after each arm, read-only
settle and free rollouts. 108 actual native free cases with
540 physical evaluation ticks across arms (180 per arm).
180 actual scoped adaptive and 180 global fixed CA3 calls;
the adaptive rule selected step 2 on two calls, step 1 on 178.
In these evolving tiny native contexts, all arms produced 3/36
individual exact free responses, concentrated seed 17; 2/18 paired
forks both eventful in every arm, **0/18 both correct in every arm**.
No new independent semantic holdout: these six are previously
explored model-unseen families, clearly separate from the synthetic
capacity-fit banks. No demonstrated language benefit. The capacity
rule is therefore an opt-in experimental read, not an accepted
context-memory improvement in the living organism.

[Raw test and language evidence](cam_phase17_adaptive_ca3_2026-12-27.json.gz),
decompressed SHA256 `04f65d23d3235eb8367086dbb205121177dd6bc0df7708fdab3a238db2d86915`.
[Receipt recheck](cam_phase17_adaptive_ca3_audit_2026-12-27.json).

```sh
python -m tools.probes.cam_native_phase17 --out phase17.json
python -m tools.probes.cam_adaptive_ca3_audit phase17.json --out audit.json
python -m pytest -q tests/test_cam_adaptive_ca3.py
```

## D. Default compatibility and decision

Compared with exact Phase XVI checkout: no-scope default inference 27/33
raw digests, 33/33 under the explicit latency/process-pointer projection;
exact owner rollback and actual wake ticks. Default native training agrees
across three seeds in initial state, whole cortex, SLL, RNG, clock, training
metrics and native free receipt. Full raw posttraining hashes differ
across processes; within-owner exact restore succeeds in each.
[Raw parity](cam_phase17_default_parity_2026-12-27.json).

Selected CPU contracts plus CAM: **3,228 passed, 8 skipped, 15 subtests
passed**, 253 selected entries (248.57 s). Seven new tests for feature
provenance, fallback, ridge fit, native read parity, invalid trajectory
and scoped ownership. Separate NightLab/native generation seam:
**1,007 passed** (78.74 s, overlapping suites). Compilation/diff check.

**Decision:** target-blind dynamic read choice is implemented and
verified as a bounded experiment. The benefit over the simpler fixed
read is very small and the raw cue wins overall in this load mixture;
no default activation or acceptance. Study the known high-load
failure explicitly with future confidence/no-match gating and stable
address retention, rather than a universal early read. Next phase
investigates predictive protected compression of native representations.
