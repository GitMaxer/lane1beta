# V399 actual native slow memory current

Actual native GenesisSynapse and USNeuronPool soma step, original external event stream, physical clock and emitted comparator receipt required. Baseline native raster digest verified. Same count/first-latency readout. Source training-only validation chooses gain; frozen on reserve. No labels or future input injected in the native execution. Learn current decoder from actual baseline observed conductance at t and compact causal state at t-1, source train only. Shuffled source targets control; standardized conductance prediction drives bounded current (not a physical unit equivalence); prediction MSE separately reported. Fit decoder per owner's train recording; freeze gain only. Fresh disjoint public recording inventory selected excluding previously observed IDs, baseline acquisition 7200 physical ticks then independent matched re-acquisition; acoustic test speakers disjoint from official training speakers.

|Owner|Mode|Gain|Correct|Spikes|Physical test clocks|Current RMS|Silent-input injections|Elapsed ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|4493|native|0.0|18/40|1641|2880|0|0|2160.77|
|4493|causal|2.0|16/40|2172|2880|0.93|406|2602.81|
|4493|shuffled|6.0|18/40|1746|2880|0.363|406|2992.78|

Owner 4493 training-heldout conductance prediction MSE: {'causal': 0.023368485271930695, 'shuffled': 0.0469430647790432, 'mean': 0.04679938778281212}.

Primary source: [dual memory pathways, Nature MI](https://pmc.ncbi.nlm.nih.gov/articles/PMC13286998/), [LIF recurrent memory, ICML](https://proceedings.mlr.press/v306/liu26do.html). This probe is an independent Lane adaptation, not the paper's end-to-end trained model, hardware or benchmark claims; current prediction and sampled classification gains are distinct.

Machine-readable [summary](summary.json), [raw native receipts](raw.json). Research-only; no main/default change or execution permission.
