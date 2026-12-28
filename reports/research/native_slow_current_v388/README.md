# V388 actual native slow memory current

Actual native GenesisSynapse and USNeuronPool soma step, original external event stream, physical clock and emitted comparator receipt required. Baseline native raster digest verified. Same count/first-latency readout. Source training-only validation chooses gain; frozen on reserve. No labels or future input injected in the native execution. Random fixed compact shared rank4/order4 LMU state or EMA, matched instantaneous projection and bounded current via native i_ext; no trained paper reproduction.

|Owner|Mode|Gain|Correct|Spikes|Physical test clocks|Current RMS|Silent-input injections|Elapsed ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|3697|native|0.0|21/40|1705|2880|0|0|3016.48|
|3697|lmu|6.0|22/40|1855|2880|0.787|404|2809.71|
|3697|ema|2.0|16/40|1709|2880|0.353|404|2970.66|
|3697|instant|0.5|21/40|1724|2880|0.117|0|2629.99|
|3701|native|0.0|20/40|1632|2880|0|0|2226.56|
|3701|lmu|6.0|17/40|1797|2880|0.736|403|2438.24|
|3701|ema|2.0|19/40|1606|2880|0.331|403|2435.09|
|3701|instant|0.5|16/40|1619|2880|0.109|0|2463.76|

Primary source: [dual memory pathways, Nature MI](https://pmc.ncbi.nlm.nih.gov/articles/PMC13286998/), [LIF recurrent memory, ICML](https://proceedings.mlr.press/v306/liu26do.html). This probe is an independent Lane adaptation, not the paper's end-to-end trained model, hardware or benchmark claims; current prediction and sampled classification gains are distinct.

Machine-readable [summary](summary.json), [raw native receipts](raw.json). Research-only; no main/default change or execution permission.
