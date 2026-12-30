# Targeted research
- Li and Hiratani, Optimal Task Order for Continual Learning of
  Multiple Tasks, ICML 2025, https://proceedings.mlr.press/v267/li25z.html .
  Their latent-factor linear analysis motivates scheduling distinct
  neighboring tasks and placing more representative tasks later;
  image/MLP results are not direct evidence for Ziwago.
- Deng et al., Unlocking the Power of Rehearsal in Continual
  Learning, ICML 2025, https://proceedings.mlr.press/v267/deng25i.html .
  Similarity relates to the relative utility of sequential vs
  concurrent rehearsal in their linear setting.
- Integrating Curricula with Replays, 2023 preprint,
  https://arxiv.org/abs/2307.05747 : experiments separate buffer
  selection, replay timing and sequence.
- The time course and organization of hippocampal replay,
  Science 2025, https://pubmed.ncbi.nlm.nih.gov/39883781/ :
  actual rat replay shows multi-timescale self-avoidance; neural
  fatigue in continuous attractor is proposed as mechanism.
- Foster & Wilson, Nature 2006,
  https://www.nature.com/articles/nature04587 : reverse replay
  of recent sequences. This motivates an explicitly separate
  reverse-order control, not an assumption that all order should
  be chronological or reverse. Our awake teaching is not SWR.
- Mattar & Daw, Nature Neuroscience 2018,
  https://www.nature.com/articles/s41593-018-0232-z : a utility
  model balancing future need and benefit. Our Y154 falsifies
  one particular frozen margin utility for STOP dose; avoid
  importing this framework as truth.

Our detached objective for an alternating permutation p of N
measured current-source feature vectors:
D(p)=sum(1-C[p_i,p_(i+1)])/(N-1)/2;
R(p)=sum((i/(N-1))*represent[p_i]) / sum(i/(N-1)),
represent=(1+mean off-diagonal cosine)/2.
J=0.5(D+R), bounded [0,1]. Incoming edge plus current slot
makes Bellman recursion exact. Both raw and centered features
are measured separately. No fitting of coefficient to held
results; proxy can fail even when numerical optimum is exact.
