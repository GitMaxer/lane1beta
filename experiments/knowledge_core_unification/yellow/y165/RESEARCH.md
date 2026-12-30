# Research grounding
- Farajtabar et al., Orthogonal Gradient Descent for Continual
  Learning, AISTATS 2020, https://proceedings.mlr.press/v108/farajtabar20a.html :
  constrain gradient movement to preserve earlier sampled outputs.
- Saha et al., Gradient Projection Memory, ICLR 2021,
  https://openreview.net/pdf?id=3AOj0RCNC2 : use activation subspaces
  separating historical interference from residual directions.
- Continuous Subspace Optimization, NeurIPS 2025,
  https://papers.neurips.cc/paper_files/paper/2025/file/1663fba7b56da1e96bed6e30546a07b0-Paper-Conference.pdf :
  maintain learning directions in a changing subspace.
- Continual-learning rules shape representational drift, 2026
  preprint https://arxiv.org/abs/2608.16141 : anchoring old
  representations can impede learning. Y144's actual sleep
  observation likewise did not support simply undoing drift.
- Interference and Retention in Continual Learning, 2026 preprint
  https://arxiv.org/abs/2607.09202 : distinguish aligned and
  conflicting functional directions. This is inspiration,
  not validation of the Ziwago mechanism.
Here our exact local rank-one writer gives a concrete test:
delta W = g q e^T. For every historical witness h, requiring
h^T r = 0 makes the residual contribution to its entire score
vector zero in represented arithmetic. Preserve quarter original
direction (existing measured interference not removed); maintain
the witness basis only, not a second model or learned labels.
A pure cache cannot confer current native source authority.
