# Y105: relaxed survival-only STOP frontier at original represented norm

Same Y104 exact native pre-STOP states, 20 actual scored STOP
updates in two Y86 protected owners; original teacher content
vs EOS margin floors unchanged. Current source full-rival margin
floor min(current positive margin, epsilon) at fixed .001/.01/
.025/.05. Native gain/error unchanged, radius of original
represented STOP direction unchanged. Apply each alternative on
independent actual FP32 W clone; full vocab, no held labels.

| epsilon | Teacher-arm STOP margin gain | Read-arm STOP margin gain | Teacher/read strict .05 floor drops | New floor drops/crossings |
|---|---:|---:|---:|---:|
| Original |1.05365|.95029|11/16|11/4 and 16/4|
| .001 |.90535|.81599|10/14|0/0 both|
| .01 |.88009|.80711|7/14|0/0 both|
| .025 |.86214|.78313|5/13|0/0 both|
| .05 |.82359|.73809|0/0|0/0 both|

Original historical teacher floor drops zero for all. Fixed
.01 retains 83.53%/84.93% actual STOP gain, with 92.27%/97.65%
original native teacher dot and same aggregate norm. The
current positive source survival local guarantee does not
protect .05 clearance or future read drift. Onset/STOP
physiology must be tested separately; use fixed .01 prospective
for margin reserve rather than tune on future held responses.
No new training, no inference route, no default.
