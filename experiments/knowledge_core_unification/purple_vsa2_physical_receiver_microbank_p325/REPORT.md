# P325 — actual native replay-trained local event readout: held semantic PASS, not online learning
440 measured native CPU ticks. Capture true physical marker and role-bound bits at 8 fit onset states and 6 eventful continuations; fit detached full-vocab local residual W (8 dimensions: presence, bipolar two bits, binding product ×2 actual response phases) using raw native predictor scores and actual physical receipts only. Fixed native global W/Θ/M, no source output label at inference, no token mask or forced EOS.
| arm | fit natural correct | held natural correct | old full output/logit exact |
|---|---:|---:|---:|
| base |0/8|0/8|6/6|
| structured physical microbank |6/8|**8/8**|6/6|
| dense random native-feature comparator |5/8|3/8|6/6|
| same structured W with swapped actual bits |3/8|4/8|6/6|
All six unqualified source probes immediate native EOS/no content, and zero microbank activation in all arms. Structured fit14/14 full-vocab capture rank1, dense12/14. Two fit responses lack natural EOS because no physical continuation—no forced recovery. Local norm cap24; same capacity dense comparator norm22.17 (not identical norm). Actual held labels four distinct, natural complete EOS8/8. This is a new detached replay-trained physical local readout entering native SLL predictor in experimental hook; not continuous online native acquisition (P305/P313 failed), not generic semantic parser/factual authority. P327 conditional 4-axis scaling and P328 independent M revision on this new learned mapping. No default/main activation.
