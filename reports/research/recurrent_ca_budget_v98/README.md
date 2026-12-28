# V.98: actual native recurrent E/I Ca-clearance budget, mean vs minimum guard

Primary context [Synaptic and intrinsic homeostasis cooperate](https://pmc.ncbi.nlm.nih.gov/articles/PMC5102317/), [Calcium Coding and Adaptive Temporal Computation](https://www.cns.nyu.edu/wanglab/publications/pdf/wang1998.pdf), V96 local mean ATP veto failed hard per-cell budget. Research-only actual native recurrent E/I pools24/8 with four native signed GenesisSynapse paths, fixed synaptic weights (verified unchanged), drive/magnitude selected independently in V67 (external1, recurrence scale2.5), optional predeclared mismatch, fresh seeds1987/1993, matched exact external stream. Stock clearance1, fixed4, prior mean Ca/ATP feedback, same feedback using **observed minimum cell ATP** instead of mean. Command next-step only, no rate forcing; actual local excitation presence gate; no shift8. Warm400,tail200,withdrawal200,return200 at drive1.5. Native comparator and refractory accounting each step. 32,000 actual native pool steps,64,000 actual synaptic ticks,512,000 cell-ticks.

| Mismatch / arm | E late | I late | Min E ATP | Min I ATP | E return | I return |
|---|---:|---:|---:|---:|---:|---:|
| no / stock |.0049|.0056|.982|.984|.0232|.0266|
| no / fixed4 |.0149|.0153|.962|.962|.0403|.0462|
| no / mean guard |.0089|.0069|.975|.980|.0227|.0269|
| no / min guard |.0080|.0066|.977|.980|.0224|.0262|
| yes / stock |.0047|.0066|.985|.982|.0234|.0269|
| yes / fixed4 |.0149|.0169|.964|.960|.0410|.0466|
| yes / mean guard |.0089|.0069|.975|.979|.0229|.0269|
| yes / min guard |.0079|.0059|.978|.979|.0224|.0259|

All late rates below .03E/.05I target. Fixed4 highest rates but many late ticks below ATP .97 (mean108–131E,109–120I/200); both guarded control arms observed zero below-floor late ticks in these runs, modestly higher late E rate than stock. Return reveals failure: mean/min guards still have ~170–181/200 below-floor ticks, worse than stock in this panel; min feedback only vetoes extra clearance, cannot prevent ordinary activity costs and residual debt. No hard per-cell budget guarantee. Withdrawal rates essentially silent across all arms; no self-sustaining balanced network. Favor constrained exposure/recovery budget and independent stronger-drive tests, not forcing target. No default parameter or production behavior changed.

Reproduce: python tools/probes/deep_research_v_recurrent_ca_budget.py --output-dir reports/research/recurrent_ca_budget_v98. Raw phase-wise ATP minimum and below-floor counts retained.
