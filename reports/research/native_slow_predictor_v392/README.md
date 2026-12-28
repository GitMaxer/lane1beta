# V392 actual native slow memory current

Actual native GenesisSynapse and USNeuronPool soma step, original external event stream, physical clock and emitted comparator receipt required. Baseline native raster digest verified. Same count/first-latency readout. Source training-only validation chooses gain; frozen on reserve. No labels or future input injected in the native execution. Learn current decoder from actual baseline observed conductance at t and compact causal state at t-1, source train only. Shuffled source targets control; standardized conductance prediction drives bounded current (not a physical unit equivalence); prediction MSE separately reported. Fit decoder per owner's train recording; freeze gain only.

|Owner|Mode|Gain|Correct|Spikes|Physical test clocks|Current RMS|Silent-input injections|Elapsed ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|3697|native|0.0|21/40|1705|2880|0|0|3063.54|
|3697|causal|2.0|22/40|2243|2880|0.933|405|3074.07|
|3697|shuffled|6.0|18/40|1759|2880|0.393|405|3116.87|
|3701|native|0.0|20/40|1632|2880|0|0|2951.38|
|3701|causal|2.0|23/40|2134|2880|0.906|405|2787.41|
|3701|shuffled|6.0|18/40|1634|2880|0.407|405|3596.76|

Owner 3697 training-heldout conductance prediction MSE: {'causal': 0.021958161145448685, 'shuffled': 0.04332146793603897, 'mean': 0.04299044609069824}.

Owner 3701 training-heldout conductance prediction MSE: {'causal': 0.024437636137008667, 'shuffled': 0.04405907168984413, 'mean': 0.0432937890291214}.

Primary source: [dual memory pathways, Nature MI](https://pmc.ncbi.nlm.nih.gov/articles/PMC13286998/), [LIF recurrent memory, ICML](https://proceedings.mlr.press/v306/liu26do.html). This probe is an independent Lane adaptation, not the paper's end-to-end trained model, hardware or benchmark claims; current prediction and sampled classification gains are distinct.

Machine-readable [summary](summary.json), [raw native receipts](raw.json). Research-only; no main/default change or execution permission.
