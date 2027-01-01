# Y88: source-only held-context drift compensation diagnostic
Research: Semantic Drift Compensation (CVPR2020
https://openaccess.thecvf.com/content_CVPR_2020/papers/Yu_Semantic_Drift_Compensation_for_Class-Incremental_Learning_CVPR_2020_paper.pdf)
estimates earlier representation drift; ESMER
(https://arxiv.org/abs/2302.11344) modulates learning by past
errors; Compressed Activation Replay
(https://arxiv.org/abs/2010.02418) regularizes intermediate
activations under memory constraints. Scheduled sampling
(NeurIPS2015 https://proceedings.neurips.cc/paper/2015/hash/e995f98d56967d946471af29d7bf99f1-Abstract.html)
addresses training-vs-inference mismatch in recurrent generation,
but Y84 ONSET mismatch is not necessarily token exposure bias.
Do not import generic classifiers or infer missing sources.

Exact current phase3 native W and source feature pairs from Y72
slab/dose arms seed3847, through actual W lineage. Leave one of
four contexts out; fit remaining27 source-only teacher/current
read pairs, predict9 unseen original source reads. No held wrapper
labels, target IDs or source authority used to fit map. Evaluate
predicted current full-vocab native W margin vs actual read.
Fixed identity, global mean residual, ridge residual .01/.1:
| Arm | Method | Mean feature L2 error | mean abs margin error | Robust wrong margin sign /36 |
|---|---|---:|---:|---:|
| Slab | identity | .995 | .279 |6|
| Slab | mean | .854 | .255 |5|
| Slab | ridge .01 | .924 | .216 |5|
| Slab | ridge .1 | .876 | .221 |4|
| Dose | identity | .984 | .293 |8|
| Dose | mean | .847 | .313 |9|
| Dose | ridge .01 | .914 | .259 |10|
| Dose | ridge .1 | .860 | .261 |9|

Prediction improves average feature distance but not reliably
native decision-margin sign. No predicted feature can substitute
for actual source-only current read/lease authority and actual
margin certificate; negative for activation. It may prioritize
which sources to refresh in future, but no current robust
qualification or claim of reduced native read cost. Continue
actual source revalidation and Y86 native alignment protocol.
