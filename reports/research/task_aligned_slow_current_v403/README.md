# V403 actual native slow memory current

Actual native GenesisSynapse and USNeuronPool soma step, original external event stream, physical clock and emitted comparator receipt required. Baseline native raster digest verified. Same count/first-latency readout. Source training-only validation chooses gain; frozen on reserve. No labels or future input injected in the native execution. Task-aligned feedback trained from source recording labels and native class mean population firing. Prior latent memory only at inference. Matched shuffled-label and readout-only controls; same actual native population, no class target supplied to current. Fit decoder per owner on training recordings; freeze gain only.

|Owner|Mode|Gain|Correct|Spikes|Physical test clocks|Current RMS|Silent-input injections|Elapsed ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|3697|native|0.0|21/40|1705|2880|0|0|2307.30|
|3697|readout_only|0.0|21/40|1705|2880|0|0|2276.29|
|3697|task|6.0|13/40|4025|2880|4.59|405|2468.81|
|3697|shuffled_label|0.5|20/40|1823|2880|0.323|405|2354.20|
|4493|native|0.0|18/40|1641|2880|0|0|2409.67|
|4493|readout_only|0.0|18/40|1641|2880|0|0|2275.72|
|4493|task|6.0|14/40|4059|2880|4.53|406|2168.87|
|4493|shuffled_label|0.5|18/40|1782|2880|0.276|406|2283.84|

Primary source: [dual memory pathways, Nature MI](https://pmc.ncbi.nlm.nih.gov/articles/PMC13286998/), [LIF recurrent memory, ICML](https://proceedings.mlr.press/v306/liu26do.html). This probe is an independent Lane adaptation, not the paper's end-to-end trained model, hardware or benchmark claims; current prediction and sampled classification gains are distinct.

Machine-readable [summary](summary.json), [raw native receipts](raw.json). Research-only; no main/default change or execution permission.
