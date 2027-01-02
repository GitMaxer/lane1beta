# GOA-YELLOW — adaptive operator routing, detached evidence

## Scope and implementation

The routing mechanism does not store facts, mutate HKB/weights, infer facts from
chemistry, or generate geometry. It selects a bounded operator using pre-action
diagnostics and independent verifier feedback. The interfaces are in
`adaptive_routing.py` and `interval_routing.py`.

Let (x) be a pre-action diagnostic vector, (a) an affordable mode,
(B) the total query work cap, (w) the explicitly metered action cost, and
(qin[0,1]) the **independently verified answer/proof quality**, not activity.
FIT targets are (Delta q=q_{after}-q_{before}) and (w/mathrm{quota}).
Small ridge fits separately predict gain and cost. The decision utility is
(hat{Delta q}-lambdahat w/B); the initial pilot subtracts an empirical
overprediction penalty. Phase 2 fits by actual predecessor and next mode
(including the untouched root query), with two-sided gain/cost residual
penalties from the worst calibration group. The robust policy uses an
empirical utility interval:
[
[Delta q_{lo}-lambda w_{hi}/B,quad Delta q_{hi}-lambda w_{lo}/B].
]
Intervals are not certified statistical coverage. If alternatives overlap the
fallback is kept. Unsupported actions do not receive invented predictions.

`WorkLedger` meters one explicit unit **before** trusted operator work; failed
calls retain already charged work, and exhausted calls cannot authorize more
units. The budget counts abstract probe/inspection operations, not wall time,
ticks, ATP or joules. Optional `resource_cap` uses normalized Q8 inputs to
monotonically shrink a cap; it is deliberately not a physical chemistry
model. A caller must bind measured physiology independently. No receipt is
a fact or proof authority.

Policy admission requires all candidate and static records to have identical
CAL query identities and caps, zero unsafe/over-budget outcomes, no aggregate
quality regression, no per-group regression versus the strongest static
quality, and at least +0.005 normalized net utility over the best safe static
baseline. Static fallback is selected on CAL, quality first and utility second.
Held runs never repair the gate. The candidate remains experimental/default-off.

## Pilot: mandatory FAST, then fitted escalation

Reproduce: `python benchmark_routing.py`.

- Four FIT seeds, three residual CAL seeds, four exclusively held seeds;
  112 FIT queries, 84 CAL queries, 112 held queries, 369/284 measured transition
  rows. Seven graph task templates; seed groups independent, templates shared.
- Source/context/version/conflict-aware fixtures; typed raw-fact exhaustive
  oracle; all modes use identical caps (12/24/48/96/160). Work counts bucket
  probes and edge inspections; prebuilt index construction excluded.
- Held adaptive **89/112**, 2,062 metered work, 56 DEEP calls versus strongest
  static always-DEEP **89/112**, 2,095 work, 81 DEEP calls. Strong depth-aware
  rule 86/112, 2,219 work; sequential 81/112, 2,687; random 70/112, 1,739.
  Zero unsafe terminal claims and zero cap violations, no unnecessary escalation
  on simple resolved direct queries. Modest 1.58% work difference versus DEEP,
  not a whole-runtime or quality improvement.

## Independent transfer gate

Reproduce: `python benchmark_routing_transfer.py`.

A separate 112-query admission cohort, independently seeded from FIT/CAL,
then 96 held queries in six different topology families. Candidate
89/112, 1,915 work on admission cohort versus DEEP 89/112, 1,931.
Normalized utility 0.753129 versus 0.751938; difference **+0.0011905**,
below the fixed +0.005 gate. **Refused**, static DEEP fallback chosen before
novel held. Novel held candidate diagnostic 54/96 and 3,273 work versus chosen
DEEP 54/96 and 3,294. Zero unsafe/cap violations. No transfer promotion.

## Phase 2: contextual initial mode, single versus cascade, interval fallback

Reproduce: `python benchmark_routing_phase2.py`.

New disjoint seeds and task families: FIT 112, residual CAL 112, independent
admission 112, novel held 112. 921 FIT/923 CAL actual transitions. All modes
share one exact direct source/context/version key probe for single-role
queries; no global graph traversal for these requests. A separate raw-fact
DFS oracle verifies finite directed typed walks, including repeated-role cycles.
The exact direct index is synthetic fixture infrastructure, not authorization
to build a second HKB.

Admission:

| Policy | Correct/112 | Work | Utility |
|---|---:|---:|---:|
| depth-aware cascade | 89 | 2,123 | .751406 |
| direct DEEP | 88 | 2,080 | .743183 |
| fitted single | 88 | 2,080 | .743183 |
| fitted cascade | 88 | 2,080 | .743183 |
| interval single | 88 | 2,080 | .743183 |
| interval cascade | 88 | 2,080 | .743183 |

All four learned policies **refused**: aggregate quality deficit, utility
threshold, and one group regret. Fallback depth-aware cascade selected at CAL.
No hyperparameter changes after held. Held novel:

| Policy | Correct/112 | Work | Utility |
|---|---:|---:|---:|
| selected depth-aware cascade | 67 | 3,588 | .537467 |
| direct DEEP | 71 | 3,373 | .575348 |
| fitted single/cascade (diagnostic) | 71 | 3,373 | .575348 |
| interval single/cascade (diagnostic) | 71 | 3,373 | .575348 |
| fast cascade | 52 | 4,847 | .392437 |
| random cascade | 54 | 3,491 | .424064 |

All arms zero unsafe/cap violations; 16 held direct-flood tasks with 32
distractors each require exactly 16 units total and never escalate, for every
policy. The candidate's apparent held gain against the selected fallback is
not admissible: direct DEEP achieves the same outcome, and the gate was
already refused. Learned variants largely collapse to overlapping operator
semantics. The robust interval containment was only 578/900 gain and 594/900
work on the independent gate (670/1,069 and 782/1,069 held diagnostic); a
coverage guarantee is unjustified.

## Tests and next direction

Run `python -m unittest -v test_adaptive_routing.py test_interval_routing.py`:
28 standard-library tests, including 5,376 separate operator/cap holdout
evaluations with an independent oracle. Metrics files retain counts by
family, owner/cap where applicable, all static/random arms, and gate refusals.

**Most promising next direction:** bind actual HKB extraction/proof quality to
materially distinct operators before another routing model. Current detached
modes largely share one search routine with different depth/cost caps; a
powerful full-search static control therefore dominates. Test heterogeneous
exact direct, incremental typed-path frontier, meet-in-the-middle, proof
verification and compatibility operator costs with a common ledger and
independent scope/version receipts. Fit only verified quality change. Do not
relax the gate, change task labels from depth, or extrapolate these fixtures to
native recurrent speech. Chemistry modulation requires real measured-state
causal comparison later.

## Phase 3: actual HKB Map / real GOA extraction and proof stage feedback

Reproduce: `GOA_HKB_CORE_PATH=/path/to/pinned/U15/core.py python -m experiments.knowledge_core_unification.goa_yellow.benchmark_routing_hkb`.

The benchmark verifies U15 SHA-256
`68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`
and records exact actual GOA pipeline, extraction, proof, and router source
SHA-256s in `routing_hkb_metrics.json`. Source bytes must not change during a
run. Synthetic independent owners use **real** HKB Map/lookup/read, physical
scope version and actual GOA GraphRequest extraction, live closure
verification, proof witnesses and measured stage work. There is no separate
knowledge index. These are not trained flat organisms or native physical
simulation. Work is extraction + verification + proof meter, not ticks.

Separate 96-query FIT, 96 residual CAL, 96 admission and 108 novel held
cohorts. FIT had 1,035 actual transition records from 2,020 stage executions
(including reexecuted prefixes), 74,574 charged units; CAL 1,039 from 2,032
stages, 74,655 charged units. All arms get the same per-query caps
64/128/256/512/1024, FAST max 90. A direct observation remains provisional
when a declared law must be audited (e.g. head collision); no direct prefix
is mislabelled as full conditional proof. Quality uses upstream HKB verdict
and exact values, not path depth. Refused/truncated stage results are retained.

Admission:

| Policy | Correct/96 | Charged work | Utility |
|---|---:|---:|---:|
| direct DEEP | 70 | 5,814 | .701508 |
| depth single | 70 | 5,814 | .701508 |
| depth cascade | 70 | 5,892 | .700873 |
| fitted single/cascade | 70 | 5,814 | .701508 |
| interval single/cascade | 70 | 5,814 | .701508 |
| ridge FAST-first cascade | 70 | 6,522 | .697760 |
| FAST cascade | 68 | 7,682 | .673962 |

**All five learned candidates refused** by +.005 empirical CAL gain gate.
DEEP single selected as the static fallback before novel held. No threshold
adjustment; root and model inputs do not include oracle status or values.

Novel guarded true/false/conflicting, multivalued/functional-path conflicts,
multiple laws, source noise, dependent head, direct-flood owners:

| Policy | Correct/108 | Charged work | Utility |
|---|---:|---:|---:|
| selected DEEP single | 76 | 8,463 | .670888 |
| fitted/interval single/cascade (diagnostic) | 76 | 8,463 | .670888 |
| depth cascade | 76 | 8,787 | .668545 |
| ridge FAST-first | 73 | 9,031 | .642356 |
| FAST cascade | 73 | 9,472 | .640999 |
| structural single | 73 | 8,198 | .643433 |
| random cascade | 70 | 8,630 | .616233 |

All policies zero unsafe positive/complete-absence claims and zero cap
violations. Actual HKB direct-flood cases never use a graph escalation;
10/12 exact, 2/12 remain hypothesis under low cap. This is weaker than
the detached exact single-key fixture and is reported as such. The strict
negative remains: learned choices collapse to strong static DEEP on this
pipeline and no adaptive efficacy is qualified. Targeted extraction or
distinct proof operators are more promising than adjusting thresholds.

Additional `test_routing_hkb.py`: 4/4 with the pinned external core; skipped
without it. The snapshot's report must not be overwritten after future
pipeline changes; rerun as an independently versioned qualification.
