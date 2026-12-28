# V597 — Identical native features, incompatible content labels
Diagnostic, research only; release not permitted. No production source changes. Receiver V596 e36a3331; current-main overlay 66bd740a verified by the retained source gate and 243 passing selected tests.

Two independent seeds (5971, 5973), official BPE vocabulary 50,257, ten actual IUPAC stores/95 training ticks each. Each capture has 26 eventful target positions (14 content, 12 EOS) at 516 dimensions and 162 physical capture ticks (including discarded scouts). The training and held-out formulations were fixed before measurement. Four norm-matched readout arms, 12 distinct held-out prompts per seed, 96 target-blind free generations total. Zero correct completed answers in every arm. Stock/CE/balanced full-margin each immediately emit EOS on all 24 cases; the joint EOS/content margin instead emits the same wrong symbol U on all 24 cases. This is not semantic acquisition or retention.

| Seed | Rank | Exact conflicting pairs | Impossible fixed-competitor rows (margin .1) | Stock worst content margin | Balanced worst content margin |
|---|---:|---:|---:|---:|---:|
|5971|16|30|6|-4.2471|-0.4886|
|5973|16|30|12|-3.5561|-0.4376|

For identical features x with different desired labels a,b, the sum of pairwise margins (w_a-w_b)^T x + (w_b-w_a)^T x = 0. No positive simultaneous margin is possible independently of optimizer or column norms. Two exact collision groups of six distinct labels each give an unconditional observed deterministic feature-only raw-classification ceiling of 16/26 rows. The ceiling is not a held-out accuracy estimate. Norm-constrained fixed-competitor upper bounds are additional necessary tests; they are not sufficiency proofs. A different upstream representation is required, not merely a larger number of readout optimization iterations.

The balanced full-vocabulary worst-margin optimizer improves worst training margins but fails all held-out content. Both anchors and non-W physiological state were restored. Data-only compressed training-feature archives (31,326 and 31,319 bytes) are pinned by archive digest, original W anchor, canonical JSON receipt pin, and independent feature/label digests. Both archives verified against actual eventful receipt rows; archives are not independent checkpoints and are not held-out observations.

Selected current-main overlay: 243 passed (236 previously selected plus 7 tests). See source_gate.txt and current_main_pytest.txt. The stock upstream native path is unmodified. Next: isolate source memories and the query→physical Mesh→readout path rather than expanding ineffective fitting.
