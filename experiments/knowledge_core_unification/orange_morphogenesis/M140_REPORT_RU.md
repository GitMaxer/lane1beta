# M140 — adaptive stopping of actual physical observations
M134 one or two observations helped; M137 showed more certainty
does not ensure more correctness. Independent CAL selects maximum
budget, min estimated gain and confidence stop with explicit
utility cost .025 per actual scalar measurement. HELD paths
not used for policy selection; physical cue support gate unchanged.
Three WISDM panels, 864 accepted seen /624 anchor,
690/503 stable physical pairs. Synonyms refused, unsupported OOD0/36.
| strategy | seen top1 | seen measurements | anchor top1 | anchor measurements |
|---|---:|---:|---:|---:|
|passive|499|0|346|0|
|fixed1|571|864|402|624|
|fixed2|569|1728|412|1248|
|fixed3|565|2592|405|1872|
|fixed4|548|3456|396|2496|
|CAL adaptive|561|792|399|708|

Adaptive reduces seen compared with fixed3/4, but **one fixed
observation remains stronger overall** (seen accuracy and anchor
cost/accuracy). Three CAL policies differed substantially. More
complex control is not justified by these data. Keep adaptive as
component candidate; no automatic execution or semantic claim.
`M140_ADAPTIVE_STOP_RESULTS.json`; [WISDM](https://doi.org/10.24432/C5HK59).
