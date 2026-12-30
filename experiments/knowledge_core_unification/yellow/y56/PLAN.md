# Y56: exact factorized full-gradient coreset for native source rehearsal
Research basis: [MIR, NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/15825aee15eb335cc13f9b559f166ee8-Abstract.html)
retrieves samples threatened by a predicted update;
[GSS, NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/e562cd9c0768d5464b64cf61da7fc6bb-Abstract.html)
uses gradient-space diversity for limited rehearsal storage;
[GCR, CVPR 2022](https://research.google/pubs/gcr-gradient-coreset-based-replay-buffer-selection-for-continual-learning/)
approximates historical training gradients with a selected coreset.
[Gradient-guided epsilon constraint, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b3c2854d9e94282a373d8fa58b567b27-Abstract-Conference.html)
targets stability slack explicitly.
[Replay and gradient alignment, CoLLAs 2026](https://proceedings.mlr.press/v330/abbes26a.html)
reports useful alignment/replay results in continual pretraining, not Ziwago.
We derive native-specific exact rank-two Gram from actual prior source
local credit factors; no dense per-sample parameter gradient. Compare
balanced fixed-dose coreset vs actual Y35 utility, risk/random and
frozen relevant margins from actual common-time archived candidate W.
No held claims, no native activation or changing actual dose.
