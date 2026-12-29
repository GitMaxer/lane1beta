# RFC-11 — Event-Triggered Epistemic Intelligence & Persistent Connectome Memory

**Research only.** RFC10's two-route search consumed 2.33x the integration MACs
of its single-route baseline; information gain was small. The objective is to
make extra thought conditional, preserving the previous evidence, physical
attempt and compute budgets. The second objective is lossless persistence of
learned expert/replay/outcome state at a closed world boundary, not a native
trainer or in-flight recurrent-state snapshot.

## 1. Cheap pre-search event gate

EventTriggeredPlanner considers only outgoing edges from the present node.
No second graph search, simulated movement, hidden task/regime label or
future feedback enters this decision. First check a per-mission event budget
(default 2), switch budget, feedback suspension, available search/energy
budget, novelty, multiple viable outgoing relations, and no confirmed direct
goal. Suppress repeat event at the same ledger version.

For each eligible outgoing edge e compute a cheap task proxy

    T(e) = physical cost + (0 if known else .75 + 2*q_failure)
           + ||anchor(destination)-anchor(goal)|| / sqrt(dim)

and use RFC10's coverage-deficit value V(e) from the frozen ticket, recent
actual worlds, and distinct visited actions in the current world. For an
observed edge V=0. Let e_task minimize T; among still-unobserved local edges
whose marginal failure cost is not greater than e_task + risk_slack, choose
one maximizing V. Trigger dual search only if its relation differs from
e_task and its value exceeds both absolute floor .45 and task value + .12.
This is a cheap proxy, not an admissible path heuristic, not a probability
bound or proof of information gain. Under rejection call the ordinary
single-candidate RFC06 planner exactly once. Under acceptance call RFC10
two-candidate search exactly once, with its unchanged integration, relative
risk, energy, unknown-edge and observation gates. Count gate edges, coordinate
work, receipt scans, actual events, switches, expansions and integration MACs.

Periodic control uses the same event budget and eligibility checks before the
proxy, with every twelfth search call staggered by a stable hash of opaque
scope. Same maximum quota, not an exactly matched realised event count.
No learning advantages are assumed.

## 2. Baseline-first deferred event gate

Independent follow-up to the low switch yield of the first series.
DeferredEventPlanner first searches for one ordinary route. If its result
has no usable hypothesis or no remaining compute budget, stop. Compare the
value of possible alternative local first actions to the **actual first
action** of that route rather than the goal-distance proxy. Require a novel
risk-compatible alternative and a value gap above .05. Run a second
two-candidate search only upon an event. Decrement expansion, generation,
potential and integration budgets by the first search's actual counters.
Sum both passes' counters in the returned search result; same physical
mission budget (search itself does not move). The new alternative must
differ in first relation and meet RFC10's complete-integration and relative
cost/energy/unknown/risk tests against the original baseline. Otherwise keep
the first hypothesis unchanged. No obligation to find an alternative if
remaining budget is insufficient. Event work in pre-gate mode denotes the
entire triggered dual call; in deferred mode it denotes the additional call.

## 3. Persistent memory and exact continuation

connectome_checkpoint.py version 1 explicit canonical JSON, maximum 32 MiB,
SHA256 payload digest. Atomic same-directory replacement via temporary file,
flush + fsync, rename and POSIX parent fsync. Restore only with a fresh
trusted template containing the exact frozen operator bank, seed expert and
policy/budget configuration; does not embed or re-fit that immutable base.

Stores learned sparse experts and parameter/support arrays, original expert
IDs, recall/eviction counters, active ID and context fingerprints, per-expert
world-balanced tournament history, chronological receipt-derived replay,
priors, event and world replay-prevention sets, cumulative work counters and
outcome calibration memory. Preserves table insertion order and reconstructs
immutable arrays. Validates finite values, schema/byte/support bounds, world
and event provenance, feature recomputation, sparse expert content identity,
tournament consistency, exact geometry/seed/config, synchronized outcome
and learner boundary. No pickle or arbitrary object deserialization. Returns
fresh objects without mutating templates. Refuses saving if either learner
or outcome memory has pending work. Recomputes only derived last_balanced;
canonical roundtrip must match original digest. Optional externally pinned
digest and minimum trusted revision reject wrong checkpoint and rollback.
Checksums alone are not authentication or automatic anti-rollback; a trusted
external high-water mark is required to reject an older valid checkpoint.
Cross-version/machine floating-point behavior is not guaranteed. This
snapshot resumes the continual learner between worlds; it does not persist
in-flight actions, physical topology, RNG, native trainer or speech.

## 4. Independent evidence and controls

All strategies use the RFC10 protected learner and outcome memory. All are
paired per seed, task and noise, with the same chronological phases
original/reversed/null/original-return/reversed-return, 40 worlds per phase,
24 action/energy budget, no post-goal acquisition. The hidden graph is
available solely to task generation, physical feedback and external evaluator.
Restart and its uninterrupted counterpart have exactly the same event
identities; every per-world result matches, state hashes match at each disk
checkpoint (every 16 worlds or phase end), and work totals match. Each restore
reconstructs from a fresh trusted learner and outcome template and a file.

* Series A (661,709,751): single, always-dual RFC10, periodic, event, restart.
* Series B (773,811,853): single, always-dual RFC10, pre-event, deferred-event,
  restart-deferred. New seeds only; introduced after Series A's low switch
  yield was observed. Do not combine to claim statistical independence of
  correlated worlds/replicas or universal superiority.
* Pilot 641 excluded. Each series 600 paired worlds, 3000 policy episodes.
  Release assertions check invariants and mechanism exercise, not superiority.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s experiments/relational_fiber -p 'test_*.py' -v
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/relational_fiber/event_audit.py --jobs 3 --out rfc11-audit.json --checkpoints-dir rfc11-checkpoints
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/relational_fiber/event_audit.py --deferred --jobs 3 --out rfc11-deferred-audit.json --checkpoints-dir rfc11-checkpoints

Checkpoint output is optional; the ordinary audit uses temporary real files.

## 5. Scope and interpretation

Integration MACs and expansion counts quantify planner work, not total
wall-clock or GPU throughput; local gate operations, expert scoring and IO
are distinct. Same aggregate task success/energy does not imply same exact
paths. Only the restart and corresponding uninterrupted replica must match
exactly. Cost reduction can be achieved by abstention from exploration;
always report event/switch counts, actual goal attainment, observations and
Brier. Do not integrate into native hot path solely on these synthetic data.
