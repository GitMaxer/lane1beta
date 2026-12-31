# P270 — Actual local comparator margins isolate the remaining physical loss
P262 corrected owner11867, all 16 new source prompts, 32 actual full-vocab teacher positions, 64 physical CPU ticks. **32/32 exact full-score receipt parity** with P262; observation hooks did not change scored outputs. Native pyramidal `NeuronOut` and frame raster validated by exact same-clock source/zone. Eight onset dry/wet pairs, 8 frames, 16 active zone-frames, 2,048 paired cell comparisons. 2,013 eligible (non-refractory in both, no down latch), 35 blocked. Actual maximum per-coordinate differences:

| Stage | maximum absolute contrast |
|---|---:|
| router and post-thalamic afferent |0.003168|
| basal AMPA |0.045345|
| apical NMDA |0.002227|
| basal membrane Vd |0.016420 mV|
| apical membrane Va |0.002178 mV|
| somatic pre-reset Vs |0.003796 mV|
| actual effective threshold |0.000576 mV|
| actual threshold-margin contrast |0.004063 mV|
| actual emitted spike/raster and final source |0 exactly|

53 eligible comparisons within 0.1 mV in either arm, 208 within 0.5 mV, 307 within 1 mV. Minimum observed eligible absolute margin 0.001816 mV; **0/2013 sign crossings**, no effect on inhibitory GABA/refractory/down identity. The input difference is real and travels to conductance and voltage, but its effective comparator perturbation is tiny; there is no discrete contrast code in these actual windows. Localize next mechanism at input-selective drive/threshold sensitivity, not output logit masking, a forced spike or wholesale D increase. This is same-owner mechanistic evidence, not a population-wide threshold prescription or acquired answer. No default.
