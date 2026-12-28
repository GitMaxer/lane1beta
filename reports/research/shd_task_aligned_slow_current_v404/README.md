# V404 actual native slow memory current

Actual native GenesisSynapse and USNeuronPool soma step, original external event stream, physical clock and emitted comparator receipt required. Baseline native raster digest verified. Same count/first-latency readout. Source training-only validation chooses gain; frozen on reserve. No labels or future input injected in the native execution. Task-aligned feedback trained from source recording labels and native class mean population firing. Prior latent memory only at inference. Matched shuffled-label and readout-only controls; same actual native population, no class target supplied to current. Fit decoder per owner on training recordings; freeze gain only.

|Owner|Mode|Gain|Correct|Spikes|Physical test clocks|Current RMS|Silent-input injections|Elapsed ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|3709|native|0.0|14/40|2754|4800|0|0|3654.21|
|3709|readout_only|0.0|15/40|2754|4800|0|0|3592.32|
|3709|task|0.5|8/40|2742|4800|0.196|1870|3850.63|
|3709|shuffled_label|6.0|12/40|3630|4800|2.42|1870|4126.86|
|4499|native|0.0|7/40|2729|4800|0|0|3478.99|
|4499|readout_only|0.0|8/40|2729|4800|0|0|3462.81|
|4499|task|0.5|14/40|2792|4800|0.315|1992|4208.85|
|4499|shuffled_label|6.0|11/40|3670|4800|2.7|1992|3685.78|

Primary source: [dual memory pathways, Nature MI](https://pmc.ncbi.nlm.nih.gov/articles/PMC13286998/), [LIF recurrent memory, ICML](https://proceedings.mlr.press/v306/liu26do.html). This probe is an independent Lane adaptation, not the paper's end-to-end trained model, hardware or benchmark claims; current prediction and sampled classification gains are distinct.

Machine-readable [summary](summary.json), [raw native receipts](raw.json). Research-only; no main/default change or execution permission.
