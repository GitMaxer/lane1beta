# RFC26-S1 — Factorial Metabolic Fiber Transfer
Prospective separate experiment, frozen while RFC26 primary CI pending. Stacked on RFC26 primary
3517c1b9f260eb76a743648ede7f13acfa1566a0 (#98), which is stacked on RFC25 (#95).
Question: does actual organism chemistry alter the same causal fiber, and does remeasuring a state-specific chart help
versus stale baseline geometry? This is not a language experiment or production retuning.

Fresh independent tiny native Flat fixture owners 2693,2699,2707. Same explicit scene6 delta gives alpha, phase2
(the prior RFC25 phase2 exhibited categorical changes); 6 physical ticks, 4-axis L1<=.36.
Within each owner fix source q, input schedule, clock, initial cortical/synaptic/recurrent state and global RNG.
Factorial counterfactual at initial source anchor: base, ATP*0.85, Ado+0.12, both. Prior RFC25 baseline zone ATP
.992–1.000 and Ado .00006–.0166 motivated bounded changes; not chosen from RFC26 HOLD outcomes. These are digital
state perturbations, not biological concentrations or medical interventions. Actual native chemistry evolves normally
during ticks. Only those two exported tensors may differ: hash entire runtime snapshot with those two exact paths
omitted; require exact same masked digest across conditions. Explicit values and different anchor pins; exact full
snapshot/RNG rollback after every measurement; same root/source/clock; no native learning or production writes.

Per condition: OFF/replicate, 8 signed full axis, 8 half-dose, 6 fixed mixed probes; identical coordinates across all
conditions to remove sampling confound; event-conditioned CellAtlas from RFC26 with no adaptivity or fitted threshold.
Two held off-grid validators per condition; two source-derived references at phase2. Candidate catalogue shared
across conditions and excludes all calibration and validation neighborhoods. Compare matched chart vs stale baseline
chart on shifted state using known-action forward error and physical inverse action towards shifted reference
effect. Baseline vs shifted effects always OFF-subtracted within condition; all 24 same-input probes/validators per
owner compared across four states (72 across independent owners). Record ATP and Ado effects, joint effect and
factorial interaction RMS (both - atp - ado + base), and native comparator/spike/source changes.
Same maximum L1 cap; realized L2 cost may differ. Stale permit is diagnostic only, never transferable authority.
Per shift research gate: >=10% reduction in validation weighted residual AND mean realized relative E for matched
vs stale, input dose cost <=105% stale. Chemical sensitivity and benefit are separate; report all shifts and
interaction without post-hoc retuning. No semantic consolidation or speech claim, no production authority.

Reproduce from repository root with torch CPU 2.6.0, numpy 2.3.5, repository dev dependencies:
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
python -m unittest discover -s experiments/knowledge_core_unification/metabolic_fiber_transfer -v
python experiments/knowledge_core_unification/metabolic_fiber_transfer/native_metabolic.py --out rfc26-s1-native.json
```
