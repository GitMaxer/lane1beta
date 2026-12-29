# Research translation: from exact orthogonality to margin-bounded credit

- Farajtabar et al., **Orthogonal Gradient Descent for Continual Learning**
  (AISTATS 2020, [primary proceedings](https://proceedings.mlr.press/v108/farajtabar20a.html)).
  Orthogonal update constraints aim at preserving previously learned
  outputs; their gradient-of-output approach motivates our measured exact
  fixed-read projection, not a proof of native spiking retention.
- Saha et al., **Gradient Projection Memory for Continual Learning** (ICLR
  2021, [authors' paper](https://arxiv.org/abs/2103.09762)).
  Retained activation subspaces from SVD motivate small protected read
  memory; P03/P04 use only actual local qualified teacher observations,
  not batch task labels or image classification claims.
- Lopez-Paz and Ranzato, **Gradient Episodic Memory for Continual Learning**
  (NeurIPS 2017, [primary proceedings](https://proceedings.neurips.cc/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html)).
  Inequality rather than strict equality constraints can allow beneficial
  movement. Here derive exact native rank-one *logit-margin* inequalities,
  not a copied GEM loss-gradient projection or replay optimizer.
- Chaudhry et al., **Efficient Lifelong Learning with A-GEM** (ICLR 2019,
  [authors' paper](https://arxiv.org/abs/1812.00420)).
  Their disjoint evaluation protocol motivates committing fixed rules
  before B. We do not claim independent generalization of the 4063 replay.
- **Restricted orthogonal gradient projection for continual learning**
  (AI Open 2023, [publication DOI](https://doi.org/10.1016/j.aiopen.2023.08.010)).
  Motivates loosening rigid subspace constraints; our mechanism is more
  narrowly an analytic scalar release under full-vocabulary old
  target-vs-rival lower-margin bounds for one native SGD update.

None of these publications establishes results on Ziwago. Original
derivation for this trial: for each actual fixed observed old read r,
native rank-one ΔW=η v eᵀ changes old target-vs-rival margin by
η(rᵀv)(e_old−e_k). Thus a bounded scalar release along the parallel
component has auditable inequalities over every rival. The empirical
question is whether it improves new physically learned knowledge while
preserving actual old free generation; it is not guaranteed by the fixed
read mathematics because native physiology and representation evolve.
