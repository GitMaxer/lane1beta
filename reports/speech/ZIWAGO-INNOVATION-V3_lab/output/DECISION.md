# Ziwago V3 Iteration 01 — result

## Decision

The first-token failure is not explained by a teacher/free mismatch in the fields archived by V2. For every returned pair, the first observed difference is absent; the replay and free branch use exactly equal selected feature vectors, and the free emission agrees with its recorded affine argmax. The failures that remain are wrong top-1 decisions on fresh events and no-event cases. This localizes the observed first loss to the feature-to-token readout or event availability, not to an observed branch divergence. It does not certify hidden state or RNG identity and does not prove causal equivalence.

The raw `night_audit.py` result remains **INCOMPLETE** (10 result records plus 6 `TRAIN provenance` rejections). The six rejected candidates use `fit_scope=paired_state`; V3.1's admissible comparison requires an ordinary frozen head with `fit_scope=all`. They are preserved as rejected candidates and were not exported. The ten `fit_scope=all` records passed the auditor's provenance and logit checks.

## Scope and counts

- Accepted ordinary-W settings: 10; each uses the same four DEV queries. These are repeated settings, not forty independent prompts.
- Preregistered `ordered_residual` entries in `factor_dev_plan.json`: 8; audited: 8.
- `ordered_only` entries in the factor plan excluded from this V3 scope: 8.
- Additional span heads: two accepted for seeds 20264000 and 20264001; no eligible span pair was found for seeds 20264002 and 20264003.
- All 12 synthetic-audit tests passed; the V3 package's 5 audit tests passed, and its synthetic audit matched the packaged expected JSON.
- Model jobs: 0. No production/checkpoint/physiology/marker writes; no `SLL.learn` or `Mesh.learn`.

## Per-setting results

See `night_result_summary.csv` and `first_decision_rows.csv`. Per-setting N is four prompts. A correct first token often does not lead to an exact four-token continuation.

## One reproducible error

Seed 20264000, raster, prompt `dev:2`, position 0: target 1119, emitted 921, target rank 6/6, NLL 1.8990 nats, margin -0.20179. A fresh event is present. Teacher-capture and free-run features are exactly equal (`L2=0`), as are the archived physical frame sequence and presented input. Recomputing the frozen TRAIN head gives the recorded free logits within 7.5e-9; emitted token equals argmax. The raw teacher capture contains zero placeholder logits, so the teacher score is explicitly an offline projection, not a live SLL evaluation. Reproduce with `reproduce_first_wrong.py <V2 output>`.

## TRAIN-only first-position probe

`train_probe_folds.csv` preserves each seed and family separately. It uses only fresh first positions and leave-family-out folds. Results are descriptive and small-N: the seed-level counts/span probes do not show a stable representation winner. Do not sum repeated probe copies across different heads.

## Next control

After architectural approval, use the same TRAIN physical frames and the same family folds to compare masked pre-pooling Mesh activity against post-pooling `span`, with neuron identity preserved in the unpooled representation. Keep the existing decoder/head frozen for the measurement and do not select parameters on DEV. This directly tests whether temporal pooling removes the discriminative signal. No run was launched in this iteration.

## Transfer artifact

`night_subset.zip`: 64 files, 137451305 bytes, SHA-256 `fdac00d3664a20020e6588536d10c3b1a4d1688f67163c3a1ebb08526b9e528b`. All exported bytes match their V2 originals; slots 213 and 241 are absent. Contracts retain 46 absolute local path fields, so recipient path handling must account for the original Windows root; the contract bytes were not rewritten.

Raw audit JSON is retained unchanged at `night_result.json`; filtered/derived summaries never replace its INCOMPLETE status.
