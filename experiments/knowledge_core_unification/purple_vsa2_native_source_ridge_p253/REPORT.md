# P253 — Source-compatible learned projection, no physical specificity gate

Two fresh actual owners11891/11903, 3,769 physical training/evaluation ticks, disjoint fit names (192 actual source-only fit receipts per owner), independently held directed role pairs. Source ridge relative fit errors .109/.124, held native raw cue cosine .731/.659 (canonical -.019/.014, packed256 -.053/.007, random320 -.024/-.071); whole Gram sham and role-swap cosine equal. This improves alignment to raw source but does not establish semantic or physical role specificity.

| arm | Mesh correct/wrong/refuse | actual spikes correct/wrong/refuse |
|---|---|---|
|stock|4/4/24|2/2/28|
|canonical64|32/0/0|22/0/10|
|packed256|32/0/0|32/0/0|
|random320|32/0/0|22/0/10|
|ridge|32/0/0|10/0/22|
|ridge role swap|32/0/0|10/0/22|
|ridge whole-Gram sham|32/0/0|12/0/20|

Ridge beats its sham in one owner (spikes6 vs0) but loses in second (4 vs12), ties role-swapped in both, packed256 best here. Source-compatible fitting (no supervision on actual held physical responses, no label injection) does not ensure physical role-specific readout. **NO-GO**. Old trained pilot only1/4 and0/4 qualified. P258 now independently localizes source→native query collapse on one properly qualified owner and P261 checks the prior CA3 preparation stage, not just another random projection. No active runtime/default.
