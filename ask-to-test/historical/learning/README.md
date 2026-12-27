# Local decoder robustness and matched budget

Pinned `22816b8`, CPU-controlled PV tie policies / synthetic eventful category cues, frozen native SLL projector measured on held-out examples. Native `LocalProjector` trains W from actual physically generated event features; forced cues and small vocabulary mean not full-language competence.

- Six difficulty configurations: 211 jointly eventful comparisons, trained 20 flips vs untrained 55. More overlapping cues reduce margin. `lane1-trained-decoder-difficulty-results-2026-12-27.json`.
- Domain-mixed training is not uniformly stronger; paired margin-aware/ridge/CE objectives tested separately. Refer to `lane1-pv-domain-learning-results-2026-12-27.json` and `lane1-pv-margin-learning-results-2026-12-27.json` for per-arm denominators and negative outcomes.
- Matched-count physiological views: paired 224/335 all-three-correct, 42/1006 pair flips vs single 198/335 and 82/1006, independent jitter 217/335 and 65/1006. Same observation budget; evidence of view-pair advantage on these fixtures rather than just more rows. `lane1-pv-matched-budget-results-2026-12-27.json`.
- `lane1-trained-decoder-cpu-results-2026-12-27.json` is the CPU-only precursor, not an actual GPU measurement.
