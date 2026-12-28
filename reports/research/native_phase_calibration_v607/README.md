# V607 — Replicated native free-response transfer on one unseen wording
Two independent actual source-trained owners (6071,6073), full 50,257-token vocabulary. Six training input prompts of equal BPE length (9), only their sensory token vectors, with **no response IDs** used to fit the stock phase map. It discovered exactly one varied input coordinate. Train actual hippocampus+spiking using stock phase mode and fit only actual eventful training teacher features under that mode. New reserve phrasings were fixed before measurement, neither appears in the input phase fit nor readout teacher fit. Six OOD element questions also distinct from training.

Each seed: 10 actual source stores/95 learning ticks; 26 eventful row captures (rank26, no exact conflicting pairs) /162 physical capture ticks; 72 target-blind actual free generations over four arms. The convex candidate changes only eight observed target columns, with explicit radius cap; 50,249 unsupported columns bitwise unchanged, all candidate outputs arise from actual full-vocab native Mesh/decoder (raw decisions incl EOS and physical receipts verified). Exact source W/non-W/clock restoration.

| Arm | Known family 0: “What symbol belongs to chemical element n?” | Known family 1: “For atomic number n, give its chemical symbol.” | OOD correct |
|---|---:|---:|---:|
| Stock consistent | 0/12 | 0/12 | 0/12 |
| Stock phase | 0/12 | 0/12 | 0/12 |
| Phase, radius cap 1 | 7/12 | 0/12 | 0/12 |
| **Phase, radius cap 1.25** | **12/12 (6/6 in each seed)** | **0/12** | **0/12** |

Cap 1.25 emits complete correct revised/stable symbols Nh, Fl, Mc, Lv, Ts, Og in family 0, on both independently seeded owners. No EOS forcing or answer substitution. On family 1 almost all outputs are EOS or incorrect U/Mc; on 12 unseen-element questions 6 EOS, 2 obsolete U, 4 incorrectly emit current symbol Mc. This is genuine matched experimental transfer on **one** new wording family, not broad generalization, no retention or safe abstention. Normal generation remains untouched.

Under the calibrated phase, cap1 certificate upper: -0.078763 (6071), +0.180435 (6073); cap1.25 lower/upper: [0.2540371,0.2540384] and [0.3534981,0.3534992]. Unlike V602, strong sensory calibration can change effective feasibility. Current outputs still depend on the input's global alignment to the observed phase coordinate; test relocation rather than treating this as complete reasoning. 302 expanded current-main tests passed (including adjacent radius/protection and phase-source contract tests). Both captured archives verified against actual eventful receipt and pinned W. No production source defaults changed; release withheld.
