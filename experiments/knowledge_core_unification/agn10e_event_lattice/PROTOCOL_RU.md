# AGN-10E — Jointly Feasible Event-Lattice & Differential Retention

## Scope and invariants

Standalone, opt-in native Flat qualification. New independent CPU seeds
19603 and 19607, 4 columns × 64 cells, initial organism created by the native
scaled owner, no master checkpoint. Parent physical source tree
`9358e3951e07ea2ecfe53f6776d7373780f39ed5`. Prior seed 19383/19411 are
development only. This first experiment is intentionally restricted to
skill A, before any persistent admission. No HKB replacement, no MESH/SLL
substitution, no native weight writes. Stock source guards, exact geometry,
conditional local reserve and nominal 0.8 per-atom dose cap remain.

1. Acquire the receiver and its role/context protection on the full existing
   native A FIT panel (six phases, two context groups, four paths × six ticks).
2. Isolate a single active pulse of physical L2=0.10 in one source zone,
   against an exact stock geometry base. Each arm has the same typed receiver
   and guards; only the declared zone may act. On phases 1,2,7,22, measure
   signed response on other zones at lag 1–3. Compare common physical clocks,
   noise and cues with the native seam. For useful signed cell edge require
   compatible roles (>0.8 cosine), shared open/cert support, concordant current
   response and positive lower envelope (20th percentile) in all four phase
   strata. No edge inferred from simultaneous correlation alone.
3. Differential retention: empirically observed protected destination margin
   erosion per actual L2 defines a nonnegative remote hazard envelope. All
   action arms share a monotonically shrinking prior observed reserve and
   cumulative debits. Missing reserve for a measured hazard vetoes action.
   This is a conservative empirical guard for *observed* hazards, not a
   formal bound for unobserved contexts, cells, nonlinear superposition or
   future physiology. A missing edge is absence of qualification, not proof
   of independence.
4. Test two dose quanta (0.025, 0.05) on the same FIT train group, phases 1 and
   2, using identical stage/noise keys. Each spread-like arm can deliver the
   chosen quantum for at most two actual successful live events per atom;
   pulse may deliver twice the quantum at one live event. All use the same
   nominal cap, and actual physical costs are measured. No forced action and
   no arbitrary smaller dose if requested exact chord is infeasible.
   Choose lexicographically by completely matched active groups, global exact
   match, count of exactly matched positive pairs, then smaller quantum.
   Independently verify the chosen quantum on other FIT group phases 7,22.
   Pullback is default; metric only if it wins with global exact receipt match,
   nonvacuous positive pairs, native calibration and zero role loss in both
   chosen train and check cohorts. Only FIT can set quantum or operator.
5. Native CAL-A uses phases 3,13,34,61 and a distinct context group. If CAL
   fails, stop before confirm; if it passes, run the predeclared confirm panel.
   This first experiment does not serialize or admit a skill even if confirm
   succeeds; a separate full serialized-solo/prior/HELD qualification is required.
   No HELD, EOS/free generation or G3 claim without that causal admission.

## Strong arms

- base: stock typed geometry, no credit.
- temporal: current covector + local event debt + qualified cross-zone graph,
  FIT-frozen operator, two exact event quanta at most.
- local_trace: same as temporal, graph modulation removed.
- no_trace: local trace and cross-zone modulation removed, same geometry,
  same live event clock and protection update.
- spread: unmodulated raw covector, constrained metric, same two quanta.
- pulse: unmodulated raw covector, constrained metric, one double quantum;
  compare per-atom and per-path cost, and report (do not demand equality of)
  per-tick differences due to deliberate timing change.
- pullback / metric: same temporal graph and debt, different constrained
  operator; one duplicates selected temporal operator as an identity check.

All arms share live antecedent transition including zero response, no-rank,
schedule-off and release. A zero live receiver never acts, even with trace
or graph. Each action needs live nonzero rank/current response, metabolic
gate, open/cert, free directional target, nonlinear positive boundary and
overall utility, exact physical L2, local and remote risk guards.

## Qualification

Tolerance 3e-6 actual FP32 L2 for every zone/atom, total, and (except pulse)
each physical event. Zero/zero counts as exact inactive but never as positive
evidence. Fit requires complete joint equality across all paths and at least
two active matched phase groups in train AND check. CAL requires all strong
receipts matched across the entire cohort and positive phases; no selecting a
favorable matched subset. Native old context signs all retained, zero old role
sign loss, real distinct role spikes and changed MESH, positive gain greater
than all nonduplicate controls, load/ATP within old envelope. Never qualify
mere action/noise or nominal cap equivalence.

The private receipt is a per-event scalar physical record after native
vector verification and rollback, not a dump of all cell traces. The separate
scalar verifier reconstructs dose/clock denominators, FIT selection, and
native CAL gate from this record. Graph fit is derived online from isolated
paired actual native events; only coverage and hazard aggregates are persisted
from that fit. This verifier cannot independently reconstruct every graph
coefficient from the exported aggregate. Private atomic panel checkpoints
store completed work even if later panel fails. Export only verified
aggregate JSON, not raw receipts or weight/state files.

## Reproduction

Run sequentially on any single host, subject to AGENTS.md limits:
```bash
E=experiments/knowledge_core_unification/agn10e_event_lattice
bash "$E/REPRODUCE.sh" --contracts
bash "$E/REPRODUCE.sh" --seed 19603 --output /private/native-19603.json
python "$E/verify.py" /private/native-19603.json --out /private/aggregate-19603.json
bash "$E/REPRODUCE.sh" --seed 19607 --output /private/native-19607.json
python "$E/verify.py" /private/native-19607.json --out /private/aggregate-19607.json
```

Local CPU dependency path should be provided via AGN10D_DEPS if needed.
Record actual Torch/NumPy runtime; never conflate independent organisms with
repetition of a single restored state.
