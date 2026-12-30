# P40 — missing zonal proposals originate before Mesh in this state
Actual P39/P37 exposed seed2963 context/dose replay. All six
native exposure receipts, five native panels, and prior window
physiology exactly match P39. 2,048 physical ticks, 263 scored
SLL updates, 56 free calls, 4 focused tests PASS.
 
| Native first-token windows | Stock first | Cap1 first | Cap1 continuation |
|---|---:|---:|---:|
| Physical ticks | 64 | 64 | 64 |
| Positive cortical spike cell-ticks | 0/65,536 | 0/65,536 | 2,556/65,536 |
| Positive spike cell-ticks with positive route gate | 0 | 0 | 2,556 |
| Frames with actual cortical spikes | 0/64 | 0/64 | 36/64 |
| Positive route-gate zone-ticks | 128/256 | 128/256 | 128/256 |
| Active route zone-ticks | 128 | 128 | 128 |
| Zonal Mesh proposals | 0 | 0 | 5,762 |
| Final zonal Mesh source cell-ticks | 0 | 0 | 5,474 |
 
Aggregate counts of positive and active zone gates are identical;
total gate weight ~64 in each 64-tick set (not proof of identical
active zone identities).
Cortical spikes are exactly zero across the initial 64 observed
tick frames (16 independently restored held queries), despite
nonzero routing, ATP eligibility and recurrent Mesh activity.
Continuation without a new token onset restores cortical
spikes on all 16 first-token windows; all 2,556 observed positive
spike cell-ticks have positive route gates. There is real
convergence from upstream spiking to actual Mesh proposals and
sources, then 8/16 exact native answers without new learning.
This is not attributable solely to competitive rejection inside
Mesh, output readout, or a zero route gate at the onset. It is
localized to cortical spike formation/latency before Mesh.
No causal claim yet about specific dendritic or neuromodulatory
submechanisms; this is one exposed state. Independent P38 verifies
recovery benefit, not this exact localization across seeds.
 
Next: compare actual membrane threshold margin, basal/apical
conductance and intrinsic timing in active routed cells at each
of the first eight native ticks. Use a fixed-dose, equal-time
comparison of source-bound onset/continuation timing, matching
network state and actual event receipts; no fabricated spikes,
global excitability raise, or post-Mesh logits. Require unchanged
healthy queries, held semantics, learned EOS and bounded latency.
No default activation or GPU.
