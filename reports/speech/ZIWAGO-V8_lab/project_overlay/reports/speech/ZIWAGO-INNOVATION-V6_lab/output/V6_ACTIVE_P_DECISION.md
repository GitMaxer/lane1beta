# V6 active P — event timing versus readout utility (2026-12-11 11:40 UTC)

## Protocol and provenance

Disposable V6 overlay only. Candidate `aligned` and rotated spatial control were captured as complete 24-prompt TRAIN windows for seeds 20264018, 20264019, and 20264020. The native reference for each seed is V6-009/010/011; active slots are 012–017. No checkpoint, learning call, production write, or label-conditioned forward was used. Each active trace has 24 prompt groups and 38 comparator rows per group (two prep plus 17 first-response physical ticks across two zones).

## Exact causal event boundary

| Seed | Aligned predicted/observed prompt divergence | Rotated predicted/observed prompt divergence |
|---|---:|---:|
| 20264018 | 5/5 of 24 | 3/3 of 24 |
| 20264019 | 3/3 of 24 | 0/0 of 24 |
| 20264020 | 2/2 of 24 | 3/3 of 24 |

All six arm×seed capture pairs matched the first changed physical tick, zone, and exact changed-cell list from the replay predictor (including the no-divergence cases): **144/144 prompts exact**. This validates only the first divergence; after it, real forward trajectories are captured, and no counterfactual continuation is inferred.

## Common-fresh native-only readout CV

For each held-out TRAIN family and seed, the 516×6 native head was fit only on the other native families. The same fitted head scored native/aligned/rotated vectors on prompts/positions fresh in all three branches. Target labels were posthoc scorer-only; `target_in_forward=false` for all 4×24 rows per capture.

| Arm | Subject hits/support | Subject mean NLL | Verb hits/support | Verb mean NLL | Joint hits/support |
|---|---:|---:|---:|---:|---:|
| Native | 23/56 | 1.587883 | 30/68 | 1.657720 | 11/55 |
| Aligned | 23/56 | 1.599083 | 29/68 | 1.664476 | 10/55 |
| Rotated | 22/56 | 1.589141 | 30/68 | 1.653186 | 12/55 |

Feature changes were present but sparse and small on common fresh subject/verb positions: aligned changed 10/44, 6/40, 4/40 vectors across the three seeds (mean L2 0.03336, 0.03924, 0.02787; cosine to native 0.99554, 0.98980, 0.99594). Rotated changed 6/44, 0/40, 6/40 (mean L2 0.02855, 0.00000, 0.02890). The readout shows no consistent direction; aligned has the same total subject hits, one fewer verb hit, and one fewer joint hit than native. Rotated reaches the best aggregate joint score.

## Decision

**Reject P as a language-quality intervention for this readout/protocol.** Keep its event-fidelity result as a lab mechanism validation, not a production change. Do not select `aligned`, tune amplitude, or infer speech improvement. Next, inspect the per-example `ΔX·W`/margin path and run a separately specified target-free local adaptation only if it preserves verb information under family-held-out evaluation. A state experiment must be independent and hold weights, prompt, RNG, and rollback fixed.

Raw source hashes, exact per-prompt first-event comparisons, CV folds, and rescores are in `v6_active_p_audit_v2.json`; inputs are the SHA-pinned raw traces and `derived_v3` captures.
