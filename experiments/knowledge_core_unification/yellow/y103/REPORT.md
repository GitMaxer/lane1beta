# Y103: STOP update is an independent source-read forgetting channel

Exact original W reconstruction from full native W0 and all
21 actual scored replay updates per arm; before/after source
read margins re-evaluated directly on represented FP32 W over
all50,257 rivals. Same 36 actual acquired source features,
fixed at pre-rehearsal common-time, not held feature selection.
Three arms, 63 real updates, 2268 current source-margin checks
(36 per update). Compare old positive floor min(m,.05) and
top-1 crossings. Exclude own current source in table (own
crossings 1 stock ONSET, zero protected arms).

| Arm | ONSET other floor losses / crossings | STOP other floor losses / crossings | ONSET other recoveries | STOP recoveries |
|---|---:|---:|---:|---:|
| Stock |22 /17|7 /2|12|0|
| Teacher trust |0 /0|11 /4|4|0|
| Read aligned |0 /0|15 /4|3|0|

The ONSET guard does what it states, but original STOP guard
only protects actually scored teacher-feature target-vs-EOS
margins in current training bank, not all-rival current source
read margins. Teacher/read arms lose frozen source sign on
train-2-0-giver-0 and train-3-2-giver-1; actual first positive
losses in five held cases were localized by Y102. Exact
STOP-induced current-source crossings remain even while original
ONSET all-rival floor proof passes. Therefore separately test
whether local STOP progress can coexist with both original
teacher protection and current-source all-rival floors, under
original represented STOP norm. No live alteration or held-label
optimization.
