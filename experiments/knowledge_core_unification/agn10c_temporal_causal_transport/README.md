# AGN-10C — Temporal Causal Transport & Adaptive Threshold Reachability

Opt-in research only. Inherited source pin: AGN-10B commit 347a6b8;
native ziwago tree 9358e3951e07ea2ecfe53f6776d7373780f39ed5.
No native weight updates, changes to SLL, HKB, ASAP, or MESH implementation.

## Hypothesis and contract

A small, physically admissible correction may fail to cross a threshold on
the issuing tick but can propagate through the dendritic and somatic state
on subsequent real ticks. The frozen two-compartment sensitivity recurrence
is a scheduling heuristic, **not** an exact future native simulation. All
actions have to pass the exact current nonlinear predictor, the context and
role tubes, the native conductance constraints, and positive signed utility.

A six-tick fork has four action windows and two unactuated release ticks.
Each nonzero local covector atom gets a fixed 0.8 L2 conductance-path-length
budget across all action windows (not 0.8 each tick). The budget is debited
using the FP32 physical candidate actually consumed. Native recurrent state
advances inside a fork, with strict rollback only at fork boundaries.
A local trace of unmet signed margin after an observed event is valid at the
next step only for continuing compatible delivered features and covector sign.
Zero current response, a skipped zone, or changed role clears its authority.
Persistent memory is the same bounded covector ABI as AGN-10B; trajectory
traces do not survive a fork.

Same-cap controls: uniform spread, first feasible pulse, last-window
pulse, temporal pullback-only, and permuted covector. Once branches
diverge, equal realized consumption is not assumed; actual dose, nonzero
dose matching, route changes, common field draws, and energy/load are
reported. The choice of the learned covector is frozen on FIT: keep each
nonzero AGN-10B first-tick anchor; only empty zones may use evidence from
the longer FIT trajectory and the frozen reach filter. The latter is not
a physical crossing. CAL and independent confirm must both show nonzero
MESH and spike changes, positive role score in independently anchored phases,
no old context/role sign losses, metabolic feasibility, improvement over
spread/pulse/late/shuffled, noninferiority to pullback, and at least one active
control with no smaller consumed aggregate dose. Solo and nonvacuous prior
replay gate admission; HELD never writes. Release persistence, directional
margins, and actual crossings are separate diagnostics.

CPU qualification seed 19383 (4x64), 19381 (8x128), 19411 (4x64).
Run from repository root with pinned dependencies in the workflow:
`bash experiments/knowledge_core_unification/agn10c_temporal_causal_transport/REPRODUCE.sh --seed 19383 --columns 4 --neurons 64 --output native.json`.

A green CI denotes physical and numerical contract integrity, not learned
language, natural EOS, or nonvacuous acquired-skill retention.
