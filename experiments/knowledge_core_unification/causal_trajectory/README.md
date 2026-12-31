# RFC-22 — Causal Semantic Trajectory Integration & Native Operator Consolidation

**Research-only; no runtime activation.** RFC21 shows prediction over archived
source-conditioned physical trajectories, not the causal ability to change them.
This RFC tests whether a compact sparse direction in a real input coordinate
system can guide recurrent Mesh dynamics. Never interpret a 256D decoded Mesh
state as an 8D actuator or push a predicted state into a live cortex.

## Verified baseline (actual RFC21 CI)

RFC21 [run 52613827406](https://github.com/GitMaxer/lane1beta/actions/runs/52613827406)
artifact 18183437729, ZIP SHA256
`311c13b15931d57767c1eb99fd5cbfaf566aee8dc2f7e557b7f0a459fd211dfc`.
96 source-witnessed native episodes, 384 measured transitions, (1,256) Mesh.
All eight panels rejected calibration; all held coverage zero. Wrapper held
shadow prediction:

| Arm | Source one-step | Shuffle one-step | Source rollout | Phase rollout | Persistence rollout |
|---|---:|---:|---:|---:|---:|
| static | .499105 | .504798 | .664960 | .655516 | 1.044952 |
| position | .430645 | .439339 | .638136 | .613661 | 2.444758 |

Source-specific shadow prediction did not beat the strongest phase baseline.
More importantly, the report-pinned wrapper checkpoints show 16/16 exact
FIT->CAL full physical replays **in each arm**, despite different document
IDs. There are 16 distinct full trajectories *within* each split, but only
16 across the two. Therefore document novelty was not physical novelty.
This is a count from actual prior CI checkpoint vectors, not synthetic data.
HOLD vectors aren't in the prior wrapper checkpoints: raw archive audit in
this RFC evaluates FIT/CAL/HOLD separately. No prior result is retroactively
promoted.

## Method

1. Read-only physical fingerprint plus near-replay audit. Reject physical
   duplicates even if source keys differ. Report shared initial states separately.
2. On disposable, fresh Cortex/Mesh, use matched signed intervention pairs on
   FIT seeds to measure a local Jacobian of two physical ticks; solve a ridge
   inverse for each externally declared reference-response prototype.
3. Freeze the 4-coordinate directions. Evaluate distinct CAL/HOLD native
   owners with identical clocks and zero-dose replay, same-norm sign sham,
   wrong-source direction, and reference. The reference is evaluator-only.
4. Gate each role using no-harm, strongest controls, protected third-tick
   response and split independence. Record measured router inputs and Mesh
   trajectory, rollback hashes and all failed arms. Store a hash-bound frozen
   component checkpoint; its external digest and evidence are required for
   replay. Never activate in production.

See [PREREG.md](PREREG.md). The A/B labels are synthetic fixture tasks, not
source-authorized knowledge, natural language or proof of native semantic
learning. Matched L2 dose means matched input perturbation norm, not matched
measured ATP. Same-owner rollback scope is the exported disposable MoE state
and global Python/NumPy/Torch RNG, not the full organism. Positive mechanical
fixture is a control for the experiment. No production interfaces, checkpoints,
trainer, decoder, or topology changed. A component qualification is not
authority for runtime consolidation; future work requires real source lineage,
native acquired owner, causal SLL/chemistry checks, old/new probes,
novel physical trajectories and actual energy measurements.

## Run

From repository root:

```bash
D=experiments/knowledge_core_unification/causal_trajectory
python -m unittest discover -s "$D" -v
python "$D/test_causal.py" --out synthetic.json
python "$D/prior_audit.py" --blue-root experiments/knowledge_core_unification/blue_path_native --out physical-replay.json
PYTHONPATH=. python "$D/native_component.py" --out component.json
```

The archive and native CI jobs are separate. A failed gate is scientifically
valid (no promotion), an integrity failure is a failing CI job. The previous
report can instead be audited with `--prior-ci PATH` (exact pinned report
and wrapper checkpoints). No GPU/full organism is needed for this fixture.
