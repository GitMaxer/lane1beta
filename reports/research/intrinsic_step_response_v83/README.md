# V.83: actual native F-I step response and threshold-offset compensation

Primary sources: [Linear versus nonlinear signal transmission in neurons with adaptation currents/dynamic thresholds](https://journals.physiology.org/doi/full/10.1152/jn.00240.2010), Benda et al. 2010; [Synaptic and intrinsic homeostasis cooperate](https://pmc.ncbi.nlm.nih.gov/articles/PMC5102317/); [M-current inhibition triggers adaptation on different timescales](https://pubmed.ncbi.nlm.nih.gov/32277041/). Research-only test of existing native dynamics, not biological time-scale calibration.

V76 bounded threshold/gain command did not reach target firing. Test actual native USNeuronPool.step F-I surface with two seeds, widths8/24/128, fixed current1.1/2.5/5 × individual gain, homeostasis tau1/40/200, threshold offset0/4/8mV. 162 fresh arms ×900 ticks =145,800 actual pool steps,7,776,000 cell-ticks. 121,500 measured-window pool steps (remaining settling ticks still physically executed). Warm400, onset50, settle150, late150, recovery150. Hard comparator receipt equality every tick, no modified native dynamics. Pair each shift with no-shift same seed/width/current/tau.

Selected mean differences across widths/seeds at shift8mV:

| Homeostasis tau | Current | Onset rate increase | Late rate increase | Late effective theta delta | Late theta-base delta | Late gap delta |
|---:|---:|---:|---:|---:|---:|---:|
|1|1.1|.02076|.00007|-8.11|-.21|-.91|
|1|2.5|.01807|.00084|-7.93|.15|-1.01|
|1|5|.01844|.00209|-7.68|.53|-1.47|
|40|1.1|.01938|.00038|-7.90|-.03|-.96|
|40|2.5|.01751|.00104|-7.92|.28|-1.15|
|40|5|.01852|.00216|-7.71|.51|-1.53|
|200|1.1|.01318|.00070|-7.48|.95|-1.30|
|200|2.5|.01553|.00147|-7.92|.25|-1.46|
|200|5|.01834|.00147|-7.81|.37|-1.57|

Direct cancellation by large opposing theta-base shift is **not supported**: effective comparator still lowered ~7.5–8.1mV at late phase, but pre-reset membrane voltage also lowers ~6–7mV, so gap only modestly changes. Onset F-I response strongly attenuates; slowing theta-base update from1 to200 does not restore target. Actual no-shift late rates mean ~.00024–.00319 across tested drives (target .03/.05); late rate gain ≤.00216. Recovery rates often below matched control (-.0004 to -.0034). Native dynamics include adaptation/reset/AHP/energy; this experiment does not identify a unique cause of the compensating membrane change. Next decompose observed conductance, reset and metabolic state using independent matched stimulus tests rather than continue blindly adding threshold commands. No default parameter changes, no recurrent biological claim.

Reproduce: python tools/probes/deep_research_v_intrinsic_step_response.py --output-dir reports/research/intrinsic_step_response_v83. Raw and matched paired measurements saved.
