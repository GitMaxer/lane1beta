# Y200 research: recurrent source history, exact matched frozen dynamics
Sources read 2026-12-30:
- [Li & Hiratani, ICML 2025, Optimal Task Order for Continual Learning of Multiple Tasks](https://proceedings.mlr.press/v267/li25z.html).
  Linear teacher-student analysis and image-learning experiments suggest
  both representativeness and adjacent-task diversity matter. This is
  relevant motivation for a matched randomized-order control, not a
  theorem about Ziwago. Y170 actual static cosine proxy was misleading.
- [Evron et al., ALT 2026, From Continual Learning to SGD and Back](https://proceedings.mlr.press/v313/evron26a.html).
  In realizable continual linear regression, the authors derive forgetting
  bounds for random single-pass orders; assumptions do not hold for a
  recurrent event-driven decoder with incomplete teacher observations.
  Same-source order without replacement is a valuable independent baseline.
- [Urettini & Carta, ICML 2025, Online Curvature-Aware Replay](https://proceedings.mlr.press/v267/urettini25a.html).
  Uses Fisher/K-FAC and KL constraints to moderate online interference;
  source-local row constraints are a narrower feasible native analogue.
  Avoid importing a full global optimizer or claiming their metrics.
- [Foster & Wilson, Nature 2006, Reverse replay of behavioural sequences](https://www.nature.com/articles/nature04587)
  and [Nicola & Clopath, Nature Neuroscience 2019, diverse interneurons and Hebbian plasticity](https://www.nature.com/articles/s41593-019-0415-2).
  Biological evidence/model for forward/reverse sequence regimes motivates
  directional controls, not equating Y175 awake teacher practice with SWR.

These motivate a mechanistic, detached fixed-feature test: can the native
local weight update alone, but allowing CE error and STOP guard to depend
on the changing W, recreate observed order difference? This is distinct
from Y170 static cosine or fixed historical gradient sum. Original actual
reverse owner supplies all24 scored teacher inputs; frozen teacher vectors
keep event status identical even when native histories differ. Actual
native diagonal reverse must reproduce W exactly before comparing variants.
