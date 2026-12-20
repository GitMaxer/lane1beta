# V6 offline checkpoint — archived H diagnostic

**Status: INCONCLUSIVE for V6; archived-data H diagnostic did not demonstrate acquisition.** No V6 model forward or free generation has run.

## Integrity and scope

- The archived V5 captures used here are `V2_lab/output/jobs/002`, `004`, and `006`, seeds `20264000–20264002`. `paired_fit.read_job()` checked the TRAIN-only capture contract, each JSONL hash against its rescore, target exclusion from forward inputs, all four teacher positions, finite 516-D features, and absence of native learning/checkpoint loading.
- The full six-class fold support is available for these three seeds. The archived seed `20264003` did not have full six-class support and was not pooled into the reported 36-query result.
- The analysis is a leave-one-family-out linear-readout diagnostic on the historical V5 training corpus. It is not V6 evidence, not free-run generation, and not a causal test of neuron roles.

## Recomputed old-corpus result

| Readout | First correct / 36 | Verb correct / 36 | First+verb joint / 36 | All four / 36 | Mean NLL on 142 common fresh positions |
|---|---:|---:|---:|---:|---:|
| Native | 14 | 10 | 3 | 1 | 1.5997 |
| Ridge | 15 | 10 | 3 | 0 | 1.5708 |
| Paired H | 15 | 11 | 3 | 1 | 1.5736 |
| Sham | 11 | 7 | 2 | 0 | 1.5728 |

The paired H readout lowers mean NLL slightly against Native but does not increase joint acquisition, and Ridge has lower mean NLL. Sham is worse on first/verb/joint counts. This does not satisfy the V6 H promotion rule and cannot select a candidate. First-position freshness was 34/36 for all heads; the denominator above counts the two silent cases as failures.

The three archived families show the cancellation directly. Paired H joint counts are `2, 1, 0` by family versus Native `1, 2, 0`: the net change is zero, with no gain in the third family. H is therefore not robust across even this small historical split.

## Why archived seed 20264003 is not pooled

The ordered-residual capture is slot 8 (slot 7 used `ordered_only` and is not the selected CV route). Its 12 prompts contain only two fresh `You` targets (token 921), both in family `train:1`. Holding out that family leaves no fresh training example for token 921, so all four readout fits are unsupported in that fold. The seed remains documented in `seed_20264003_support_audit.json` but is excluded from the three-seed aggregate; no unsupported result is converted into an error or zero.

## Error-margin attribution

The selected out-of-family errors are retained in `legacy_cv_failure_analysis_v4.json`, including prompt, gold response, target/predicted BPE IDs and surfaces, target-minus-predicted logit margin, and top feature-coordinate contributions. Examples:

- Seed 20264000: `You run uphill.` → target `You`, Native predicts `They`; margin −1.7494. Paired H shifts that same target-vs-`They` margin by +0.5762, insufficient to flip it. On `They walk uphill.`, `walk` is ranked below `run` by 0.7786; H shifts the margin +0.2325.
- Seed 20264001: `You walk uphill.` → `You` vs `They`, margin −1.6891; H shifts +1.4430 but does not reverse the ranking. `walk` vs `run` margin −0.8134; H shifts +0.5127.
- Seed 20264002: the first position is `You` vs `walk`, margin −0.7557; H shifts +0.8300. The action position is nearly tied but wrong (`walk` vs `<EOS>`, margin −0.0328); H shifts it −0.1687, in the wrong direction.

The archived 516-D readout vector is four 128-D temporal latent bins plus four scalar activity summaries (`rescore020.features`). For first-token OOF margins, about 73.7% of the absolute margin contribution on wrong cases comes from the fourth bin; correct cases are similarly concentrated there (79.5%). For the action position, the four bins contribute more evenly on both correct and wrong cases. The four scalars together contribute under 0.05% of absolute margin attribution (under 0.015% each). Thus the first-token errors do not point to a unique temporal bin being absent: the same late-bin concentration appears in correct cases. The coordinates are readout projections, not identified biological cells.

## Harness review before spending a model slot

Static review found a false-negative in the exception rollback probe: it compared restored Python bound methods with `is`, even though attribute access produces a new bound-method object after the correct instance-level monkeypatch is removed. Replaced that comparison with owner/function identity and extended the check to `present` and `prepare_query`. The corrected runner passed 30/30 supplied+lab contract tests and `py_compile`; this reduces the chance of spending an A/A slot on a harness-only false failure. Real dynamic rollback remains unverified until a model job passes the resource gate.

## Current V6 gate

The corrected local launcher reads the package's delivered `SHA256SUMS` and has passed 17/17 package pins and 12/12 production pins. After the exception rollback probe, TDR fixture override, fitted-head hash-order issue, and sparse-callback classification were corrected, 33/33 package+runtime tests pass with no skips and `py_compile` passes. The newest valid V6 preflight (`preflight_20261211_012038.json`) returned `BLOCKED_RESOURCE`: 4,630,261,760 bytes available (~4.31 GiB), 1,852,104,704-byte computed process cap (~1.73 GiB); the V6 gate requires at least 5.50 GB available and a 2.00 GB cap. The preflight explicitly says `torch_imported=false` and `model_started=false`. No model slot or reservation exists.

## Runtime route and TDR state audit

Static inspection confirmed the route calls `_language_token_distribution(..., use_tdr=True, ablation=None)`. The V2-derived fixture had also forced `c.tdr_enabled=False`, which silently disabled that path. The assignment was removed in the disposable V6 fixture, the launcher now rejects its return, and the runner checks that TDR remains enabled. This fixes a lab wiring defect; it does not establish that TDR improves a decision.

The clean fixture creates a fresh `DendriticPlateauMatrixReadout` and explicitly initializes `language_memory_records=[]`; therefore its startup `col_to_tok` map is empty and it has zero episodic records. With the production retrieval guards, `_language_tdr_context_scores` returns no TDR context when the map is empty. The new trace records the enabled flag, bank token IDs, Pool C flag, episodic count, and each token's evidence ledger. Consequently, any future V6 result from this fixture can assess the neural route/readout under the stated no-checkpoint setup, but cannot be represented as a successful memory retrieval or as validation of trained TDR knowledge.

This boundary is intentional: no synthetic or label-derived memory records were injected. To measure retrieval efficacy later, a separate authorized, provenance-pinned lab condition must populate the bank from permitted TRAIN exposure and report the resulting token map and record counts before evaluation.

## Frozen-head provenance and mutation guard

The runtime originally hashed initialized `W` before installing an optional fitted head, then labelled that hash as the branch baseline. It also checked only E/T for every job and W only in capture jobs. The lab-only runner now records both pre-head initialization and post-load baseline hashes, records the head file and matrix SHA-256, verifies that the installed W bytes match the matrix digest, and compares all `E/T/W/Z/R` hashes at terminal. This closes a provenance/guard gap before using any fitted head; the final 33-test run contains the regression check and had zero skips. No V6 forward has validated the guard dynamically yet.

Sparse-route classification is also fail-closed: a missing zone is recorded as sparse only if no comparator callback is pending and at least one expected zone was not observed. An incomplete observer callback can no longer be mislabeled as biological route sparsity.

## V6 cyclic-Sham support caveat

The planned sham maps `(response_code + sorted_family_index) % 4`. With four response codes and six families, family offsets repeat. An exact label-only audit on the V6 design found 32/240 true-response edges in the six-family all-fresh TRAIN fit (13.33%) and 16/160 (10%) for every leave-one-family-out fold, assuming all feature rows are fresh. This is potential control contamination, not a feature result. The actual fraction and edge losses depend on observed fresh-event support and must be recomputed from V6 captures. Retain the predeclared sham arm, but require the protocol's common-support comparison before using paired-vs-sham as H evidence.

## Tie and fold-isolation audit

The saved `legacy_cv_tie_leakage_audit.json` independently refit the same four heads within each leave-one-family-out fold, then scored only the omitted family's fresh rows. Across 142 fresh scored positions per arm, no top-logit tie occurred at tolerance `1e-9` for Native, Ridge, Paired H, or Sham. All 9 seed×family folds had disjoint training and held-out sequence IDs and all 4 arms had full class support. The audit ran under the limiter at a 0.07 GB peak. This closes the old-data tie/leakage checks; it does not add a new V6 forward result.

Next informative step remains the V6 passive TRAIN capture (M) on the predeclared seeds, following an A/A harness check, then the frozen, paired free-run route only if the per-run resource gate passes. Do not select or activate H/P from this archived diagnostic. The latest check is still resource-blocked; no model initialization was attempted.
