# GOA-YELLOW — learned ordering of admitted typed frontier slots

## Mechanism

Instead of selecting a whole solver, `frontier_ordering.py` schedules the
next actual HKB slot among reachable pending states of explicitly declared
ordered paths. A state is (declared law, path position, actual subject).
A guarded body cannot enter the agenda until its actual current functional
guard is observed and matches. Each slot is read from the immutable owner
exactly once; all matching observation rows are admitted together or the slot
remains unresolved. Shared consumers merge the pending key; already closed
slots are reused by other path positions. No unseen row count, source value,
target, truth label, or global geometry guides selection. Scope/generation
pins and exact observation receipts are preserved. No new fact store,
weight change, or semantic execution permission.

The result is a normal PlannedExtraction independently checked by the
actual path-plan verifier and current-slot closure verifier, then the
existing proof reasoner. Positive fact/derived output requires both complete
declared plan and independent plan closure and complete proof. Observed
functional contradiction can safely refuse without expanding unrelated
remaining branches; partial evidence may retain explicit hypothesis path
witnesses but cannot become proof. The actual root `read_path`
(linear/trie dispatch, independent transport verifier and proof) is the strong
external static baseline under the same total cap and common FAST probe.

Static scheduling controls are depth-first, breadth-first, structural
best-first (guard, shared consumers, functional closure, shortest remaining
chain), and seeded random. They share exactly the same slot acquisition
engine. All candidate scans/sort estimates, declaration/cache/transition
operations, whole-slot reads and model lookups are charged prospectively.
Up to three alternate candidates use two-level relative numeric context
lookups (guard/functionality, remaining depth, shared waiters, pending
count, remaining work), never fact IDs. Model state consists only of
group-supported verified quality/cost deltas.

## Actual downstream feedback protocol

Fresh 108 FIT / 108 residual CAL / 108 GATE / 108 novel held HKB owners.
For each FIT/CAL query first run the structural trajectory. At the first
three branching decisions, each of the top three alternate **admitted**
candidates is tested by replaying the exact earlier prefix on the same
immutable owner, charging the model selection fee at the intervention step,
then continuing with the fixed structural policy. Relative target is final
independently scored exact upstream HKB answer/semantic refusal and actual
total utility versus original structural trajectory. No node count or
visited-slot proxy. Whole owner histories are split by disjoint seed groups.
Real attempted rollouts retain their denominator; in this experiment every
forced action was applied. A finite single-intervention target may not predict
multiple switched interactions, which is an explicit limitation.

FIT: 332 actual rollouts, 332 applied, 246 branching states, 440 other
alternatives predeclared outside the sampling allowance; 183,906 charged
work. CAL: 330/330, 244 branches, 450 omitted, 181,493 work. Fifteen supported
relative feature/context estimates; five mean-positive, **zero safe-positive**.
No CAL-approved safe key. Learned mean must pay its per-step lookup fee;
inactive safe table bypasses the model entirely with zero feature work.
Admission requires no unsafe/cap violation, no aggregate or per-owner quality
loss, and ≥.005 normalized utility gain over strongest static. Hypothesis
witness counts are scored separately, never used to promote exact result.

## Admission

| Policy | Correct/108 | Work | Hypothesis witnesses (expected endpoint) |
|---|---:|---:|---:|
| **actual exact path (linear/trie)** | **78** | **24,289** | 0 (0) |
| structural | 70 | 28,410 | 7 (5) |
| depth-first | 65 | 29,874 | 12 (8) |
| breadth-first | 68 | 29,935 | 0 (0) |
| random | 67 | 30,199 | 6 (5) |
| mean learned | 68 | 28,864 | 5 (3) |
| safe learned (inactive structural) | 70 | 28,410 | 7 (5) |

Both learned variants **strictly refused**; mean actually makes 94 alternate
selections and pays 1,208 feature units; safe has no active switch and no
feature fee. Exact path selected before novel held. No gate/held-based
threshold or parameter adjustment.

## Novel held

Novel typed topology owners include sibling late conflicts, conflicting
mixed guards, wide reconvergence, multiple shared laws, competing short and
long chains, corroborating source rows, heterogeneous fanout, repeated-role
cycles and direct-flood observations.

| Policy | Correct/108 | Work | Hypothesis witnesses (expected endpoint) |
|---|---:|---:|---:|
| **gate-selected exact path** | **76** | **27,858** | 0 (0) |
| structural | 68 | 33,169 | 9 (6) |
| depth-first | 64 | 35,411 | 12 (8) |
| breadth-first | 62 | 35,751 | 2 (1) |
| random | 63 | 36,363 | 7 (6) |
| mean learned (diagnostic) | 66 | 34,138 | 8 (4) |
| safe learned (inactive structural) | 68 | 33,169 | 9 (6) |

All arms zero unsafe terminal/positive/refusal claims and zero cap violations.
Mean 94 alternate selections and 1,417 separate feature work on held, but
quality regresses even relative to structural. Hindsight menu ceiling
79/108 gate, 77/108 held; not a deployable policy or general impossibility
theorem. The stronger exact path's lack of hypothesis outputs is not counted
as a loss of exact quality. Depth-first's extra partial expected-endpoint
witnesses remain hypotheses, not facts, proof or qualified adaptive gain.

Accounting localization: held exact path acquisition 6,115, independent
verification 13,486 and proof 4,801 units; structural agenda acquisition
14,234 including 8,666 selection scans/sort, verification11,474 and
proof4,203. Learned acquisition15,450 incl 8,496 selection and 1,417 extra
feature units. Repeated candidate rescans dominate agenda cost; independent
verification budget remains a second bottleneck. Thus no evidence that
more sophisticated model selection is the right optimization before cheaper
incremental agenda management.

### Accounting audit (preserved)

Initial protocol charged the shared structural ranking sort but omitted a
second deterministic sorting estimate for depth, breadth and random controls.
The original source/metrics are retained separately in development scratch.
Corrected prospective charge was applied with **identical locked FIT/CAL/
GATE/HELD seeds, model and thresholds**. FIT/CAL, gate decisions, structural,
learned and strongest path numbers are exactly unchanged. Before correction,
held depth68/108 at33,416, breadth66/108 at34,162, random68/108 at34,271.
Corrected figures above charge the additional sort before selection, retain
all attempts and no unsafe/cap violation. This is a metering correction, not
held-driven model selection.

## Recommendation and tests

Retain actual exact path-read as strongest static fallback. Learned frontier
ordering is **not qualified**; safe empty table must incur zero model fee.
A more promising next experiment is an incremental bounded agenda with cached
priority keys/consumer counts and lazy heap updates only when states arrive,
rather than rescanning/sorting all pending slots each decision. Keep source
verification, all-or-nothing closure, independent full-plan proof validation
and metered ordering unchanged in authority. Then compare new data-driven
ordering only when fee fits prospectively; no threshold relaxation.

Run with exact recorded source pins and pinned HKB core:
`GOA_HKB_CORE_PATH=/path/to/U15/core.py python -m experiments.knowledge_core_unification.goa_yellow.benchmark_frontier_ordering`.
`test_frontier_ordering.py`: **7/7 passed**, including actual single-read
admitted slot audit, exact independent closure, forged slot removal and
unadmitted forced-target rejection, 100 actual policy/cap safety checks,
counterfactual replay, empty model zero fee, group calibration/identity-free
features and full paired gate contract. Tests skip actual HKB cases without
pinned external core.
