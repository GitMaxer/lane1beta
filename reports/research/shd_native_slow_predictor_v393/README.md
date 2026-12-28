# V393 actual native slow memory current

Actual native GenesisSynapse and USNeuronPool soma step, original external event stream, physical clock and emitted comparator receipt required. Baseline native raster digest verified. Same count/first-latency readout. Source training-only validation chooses gain; frozen on reserve. No labels or future input injected in the native execution. Learn current decoder from actual baseline observed conductance at t and compact causal state at t-1, source train only. Shuffled source targets control; standardized conductance prediction drives bounded current (not a physical unit equivalence); prediction MSE separately reported. Fit decoder per owner's train recording; freeze gain only.

|Owner|Mode|Gain|Correct|Spikes|Physical test clocks|Current RMS|Silent-input injections|Elapsed ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|3709|native|0.0|14/40|2754|4800|0|0|5177.20|
|3709|causal|2.0|9/40|3616|4800|0.916|1870|4035.99|
|3709|shuffled|2.0|14/40|2736|4800|0.0898|1870|4949.96|
|3719|native|0.0|14/40|2783|4800|0|0|4746.10|
|3719|causal|2.0|12/40|3781|4800|0.98|1960|4093.00|
|3719|shuffled|2.0|13/40|2806|4800|0.138|1960|4158.40|

Owner 3709 training-heldout conductance prediction MSE: {'causal': 0.026810403913259506, 'shuffled': 0.049111757427453995, 'mean': 0.048494912683963776}.

Owner 3719 training-heldout conductance prediction MSE: {'causal': 0.02284698188304901, 'shuffled': 0.049515821039676666, 'mean': 0.04701756313443184}.

Primary source: [dual memory pathways, Nature MI](https://pmc.ncbi.nlm.nih.gov/articles/PMC13286998/), [LIF recurrent memory, ICML](https://proceedings.mlr.press/v306/liu26do.html). This probe is an independent Lane adaptation, not the paper's end-to-end trained model, hardware or benchmark claims; current prediction and sampled classification gains are distinct.

Machine-readable [summary](summary.json), [raw native receipts](raw.json). Research-only; no main/default change or execution permission.
