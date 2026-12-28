# V400 actual native slow memory current

Actual native GenesisSynapse and USNeuronPool soma step, original external event stream, physical clock and emitted comparator receipt required. Baseline native raster digest verified. Same count/first-latency readout. Source training-only validation chooses gain; frozen on reserve. No labels or future input injected in the native execution. Learn current decoder from actual baseline observed conductance at t and compact causal state at t-1, source train only. Shuffled source targets control; standardized conductance prediction drives bounded current (not a physical unit equivalence); prediction MSE separately reported. Fit decoder per owner's train recording; freeze gain only. Fresh disjoint public recording inventory selected excluding previously observed IDs, baseline acquisition 14400 physical ticks then independent matched re-acquisition; acoustic test speakers disjoint from official training speakers.

|Owner|Mode|Gain|Correct|Spikes|Physical test clocks|Current RMS|Silent-input injections|Elapsed ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|4499|native|0.0|7/40|2729|4800|0|0|4291.58|
|4499|causal|2.0|9/40|3655|4800|0.903|1992|4578.01|
|4499|shuffled|2.0|8/40|2732|4800|0.0798|1992|4298.69|

Owner 4499 training-heldout conductance prediction MSE: {'causal': 0.026771806180477142, 'shuffled': 0.054381027817726135, 'mean': 0.05374946445226669}.

Primary source: [dual memory pathways, Nature MI](https://pmc.ncbi.nlm.nih.gov/articles/PMC13286998/), [LIF recurrent memory, ICML](https://proceedings.mlr.press/v306/liu26do.html). This probe is an independent Lane adaptation, not the paper's end-to-end trained model, hardware or benchmark claims; current prediction and sampled classification gains are distinct.

Machine-readable [summary](summary.json), [raw native receipts](raw.json). Research-only; no main/default change or execution permission.
