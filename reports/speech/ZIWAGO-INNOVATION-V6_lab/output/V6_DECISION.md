# V6 decision — consolidated result (2026-12-11 11:40 UTC)

**Overall status: INCONCLUSIVE.** Both registered candidate workstreams were completed on the new TRAIN captures, but neither earned promotion, and the task therefore did not proceed to DEV/CONFIRM or free generation. The causal P intervention itself is verified at the first event boundary; it did not produce a stable improvement in the frozen readout.

## Decision by workstream

| Workstream | Status | Result |
|---|---|---|
| M — event comparator and capture | **PASS for measurement integrity** | V6-009..017: three native, three-seed TRAIN captures plus six active P captures; source/package pins passed at every launch. |
| H — paired SLL readout | **REJECT / no promotion** | Pinned `paired_fit.py`, six family-held-out folds per arm and seed. Paired H: first position 25/72, second 20/72, joint first two 12/72, exact four-token 5/72; native is 23/72, 30/72, 11/72, 5/72. H loses 10 second-position hits; it misses the registered joint gain requirement. Ridge reaches 12/72 joint but is not a valid alternative promotion because it does not meet the registered improvement threshold. |
| P — aligned threshold intervention | **REJECT / no language-benefit promotion** | Predicted first divergence matched live raster at the exact physical tick, zone, and cells in **144/144** active branch-prompt cases. Yet common-fresh family-held-out scoring with one native-only W per fold gives native/aligned/rotated joint **11/55, 10/55, 12/55**. No aligned advantage over the rotated control. |
| State × speech | **NOT TESTED** | Registered V6 fixes `state_ticks=0`; seed variation is not evidence of state causality. |
| Free BPE generation | **NOT RUN** | No H/P candidate was promoted; no fitted-head generation, DEV/CONFIRM, OLD, or ORDER result is claimed. |

## H — pinned TRAIN family-held-out counts

All 12 seed×arm protocols (three seeds × four arms) had six supported folds, 72 supported fold fits total. The full six-class vocabulary remained enabled. Fresh support is shown separately from the 72 prompt denominator:

| Arm | Pos 0 hits / fresh support | Pos 1 hits / fresh support | Joint pos 0–1 hits / common support | Four-token exact |
|---|---:|---:|---:|---:|
| Native λ=.001 | 23/56 (72 prompts) | 30/68 (72) | 11/55 (72) | 5/72 |
| Paired λ=.1 | 25/56 | 20/68 | 12/55 | 5/72 |
| Ridge λ=.1 | 26/56 | 21/68 | 12/55 | 5/72 |
| Sham λ=.1 | 25/56 | 19/68 | 11/55 | 6/72 |

Paired H moves first-position hits up by two, but reduces second-position hits by ten and improves joint by only one. Its held-out mean NLL over common fresh positions is 1.532576 vs native 1.531012; this does not meet the selection rule. Sham's one exact increase is not evidence to select a head.

## P — event fidelity and information reaching the readout

The paired intervention captures cover 24 prompts per arm on each of seeds 20264018/19/20. `aligned` predicted/live changed prompts were 5/5, 3/3, and 2/2; `rotated` were 3/3, 0/0, and 3/3. For each of six seed×arm captures the first divergence tick and exact cell identity (or no divergence) matched on all 24 prompts: 144/144. This validates the bounded replay boundary, not language quality.

On common fresh support, the native-only family-held-out head scored:

| Arm | Subject position | Verb position | Joint subject+verb |
|---|---:|---:|---:|
| Native | 23/56; NLL 1.587883 | 30/68; NLL 1.657720 | 11/55 |
| Aligned | 23/56; NLL 1.599083 | 29/68; NLL 1.664476 | 10/55 |
| Rotated | 22/56; NLL 1.589141 | 30/68; NLL 1.653186 | 12/55 |

The event intervention reaches a small subset of SLL vectors, but the distribution is seed- and prompt-dependent and the misaligned control is at least as good on the joint score. Keep P as a verified event-timing capability in the disposable lab; do not integrate it into production or use it to claim useful speech.

## Integrity and resources

- 17 protected model invocations are recorded; 16 returned 0 and V6-004 returned 2. That failed run is retained, not hidden. All 17 slots were one-shot; no retry of a launched model job occurred.
- One resource preflight at 11:18:16Z blocked before model init with 5,476,745,216 B free; no slot was reserved. The later preflight passed at 11:21:47Z and V6-016 ran once. No user process was killed and no resource limit was overridden.
- Latest passing preflight: RAM 5,504,794,624 B; process cap 2,201,917,849 B; hard limiter 13% RAM / 30% CPU. Full captures V6-009..017 peaked at 1.15–1.16 GB under the 2.22 GB child cap.
- Latest targeted postprocess suite: **22/22 passed**. The previously recorded V6 harness suite is 59/59. No Torch import occurred during postprocessing or analysis.
- No checkpoint was loaded; all trace terminal records report zero learning calls. No production code, physiologic constants, weights, or checkpoint were edited by this iteration. Production `ziwago/core/neuron.py` remained at the V6 registered SHA-256 `5234c348e48d5ff4096910453e0f732bb2928867dee3b8811be79c9f847e199a`. Git reports that file modified relative to HEAD; that delta was already part of the registered baseline and its origin is outside this iteration.
- The temporary edit to `paired_fit.py` was removed; its original package pin `7942a6de5deb9adb93a80d5239432fe6a39cfa08249a7662aa8423b44dbdeeb2` is restored. The bad derived-v2 outputs are preserved in the lab; `derived_v3` is the authoritative fit-reader-compatible output.

## Next highest-information experiment

Do not add another threshold amplitude or generate with an unselected head. First test whether a small, target-free, local readout update on native TRAIN can preserve the verb while improving the first token under the actual P event distribution; evaluate with family-held-out paired support and a rotated control. In a separate protocol, test state causality with the same weights, prompt, RNG, rollback, and a valid Episode boundary that excludes neutral state ticks. Keep both in disposable lab copies until they pass.

Evidence: [`V6_ACTIVE_P_DECISION.md`](V6_ACTIVE_P_DECISION.md), [`v6_h_cv_support.json`](v6_h_cv_support.json), [`v6_active_p_audit_v2.json`](v6_active_p_audit_v2.json), [`v6_train_cv_3dev_seeds_v2.json`](v6_train_cv_3dev_seeds_v2.json), `ledger.jsonl`, per-job specs/traces/logs, and preflight/resource logs.
