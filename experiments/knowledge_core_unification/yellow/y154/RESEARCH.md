# Scientific context (not native efficacy evidence)
- Gradient-Guided Epsilon Constraint Method for Online Continual
  Learning (NeurIPS 2025), https://papers.nips.cc/paper_files/paper/2025/file/b3c2854d9e94282a373d8fa58b567b27-Paper-Conference.pdf :
  separates the learning objective from an explicit tolerance on
  deterioration of memory performance. Already examined in Y56/Y97.
  Here the actual native source margin is an exact scalar constraint,
  not a replacement of the local three-factor SGD rule.
- PaLoRA: Paced Low-Rank Adaptation for Continual Learning
  (October 2026 preprint), https://arxiv.org/abs/2610.04226 :
  under its stated leakage model argues both direction and size of
  update matter, with rank-dependent pacing. Not direct transfer of
  LoRA or the rank law to this physical SNN; test exact actual source
  margin capacity rather than assume that law.
Observed Y154 zero-dose optimum despite positive native quarter result
is an engineering reason to separate actual progress and protection.
