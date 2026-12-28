# V61 — actual public-BPE multi-token online local readout

02:34–02:38 UTC. [Fast weight delta](https://proceedings.mlr.press/v139/schlag21a.html)
and [Nested Learning](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/)
motivate a one-pass fixed-shape native projector experiment.
Actual native public GPT2 BPE/VSA, SHA-pinned V27 assets and
tokenizers oracle42/42, new original two-color order task;
two actual BPE output tokens and native EOS, same matched
bag but reversed order, separate train/heldout templates.
Two fresh full native Flat owners (2×128, coincidence SLL,
registered fixed287 tokens, no pretrained weights or G3),
common actual train-only physical capture from each initial
owner. 48 eventful teacher positions,0 eventless,224 actual
acquisition ticks. Per arm restored exact initial owner then
only projector set; independent native free rollout, no token
mask/repair, all registered tokens compete, native EOS. This
research branch capture is not current-main cross-path admission.

Centered onehot target; normalized delta W←W+eta*x
(y−xᵀW)ᵀ/||x||², eta1/.25, zero start. Exact recursive
least-squares P=(λI+Σxxᵀ)⁻¹, gain P x/(1+xᵀP x),
same λ=.001 as native ridge. No old rows retained, but
FP64 W state1,184,736B, RLS additionally2,130,048B inverse
(3,314,784B total), native output W FP32 592,368B.
Native ridge training stats separate (Gram+cross+counts).
Across four old/new fits RLS output maximum absolute delta
from native ridge ≤4.66e−10, not bit-exact 3/4; native
rollout aggregate identical in this panel.

|arm|old fit old first/8|cumulative old first/8|cumulative new first/8|exact completions/24|
|---|---:|---:|---:|---:|
|ridge|4|3|1|0|
|delta1|1|0|1|0|
|delta.25|0|0|0|0|
|RLS|4|3|1|0|

96 actual independent native free rollouts,870 physical
free ticks, zero eventless, zero complete two-token+EOS,
zero both-swapped pair exact. Delta frequently immediately
EOS (not success); ridge often repeats same color such as
"black black". RLS reproduces mathematical fit but not
language skill. Two focused tests. No default activation.
Next V62 compress sufficient statistics into observed-feature
subspace with explicit rank/approximation evidence and compare
actual native ridge readout on new material-family tasks.
