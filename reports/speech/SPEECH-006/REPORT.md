# SPEECH-006 — evidence report

**Status: PARTIAL / BLOCKED_RESOURCE.** Static review and diagnostic-contract checks completed. Required dynamic experiments were not run. No result here demonstrates natural recovery or a causal train/eval forward difference.

## Resource decision and launch accounting

Preflight observed 17.11 GB total physical RAM and 3.05 GB free. Under the required `ram-pct=55`, `ram-free-pct=40`, `cpu-pct=40` cap, the child memory cap computes to 1.22 GB. The prior SPEECH-005 limited run failed during Torch DLL initialization at a 1.31 GB Job Object cap. Because the current allowed cap is lower, SPEECH-006 launched **zero** model jobs (0/4); there was no retry and no limit increase. This is `BLOCKED_RESOURCE`, not evidence that recovery fails. `launch_ledger.jsonl`, `resources.log`, `commands.txt`, and the retained S005 failure log record the decision.

## Completed

- Static inspection of the whole-organism idle path, training wrapper, pre-query reward, plasticity gates, dwell input, evaluation context, and output mapping. No whole-organism passive-idle API was found. The permitted fallback would be a `ZERO_INPUT_LIVING_TICK`, which still advances chemistry/cortex and may run queued replay at phase transition; it was not invoked.
- Corrected the SPEECH-005 mesh score extractor contract: `mesh_decoder` is authoritative when auxiliary heads are off; `spiking` is authoritative when they are on. Missing expected keys are failures; all-zero numeric output is distinct from missing output; vocabulary order and raw SLL score equality are checked.
- Recomputed historical S005 denominators and split metrics offline, without loading the model. The proper denominator is 20 content targets and 8 EOS targets per arm, not 24 content targets. A/B scored 8/20 content positions; C/D/E scored 0/20. All EOS positions were eventless. A→B common-support mean NLL: train 2.8328955→2.4462812 (n=4), held-out 2.8325090→2.4691074 (n=4), pooled 2.8327022→2.4576943 (n=8). Top-1 remained 0/8 on scored common support; unconditional content top-1 was 0/20 per arm. See `SPEECH-005_historical_correction.md` and `metrics.json`.
- Seven pure tests passed. They cover extractor branch selection, absent-vs-zero behavior, vocabulary/value matching, and denominator/common-support rules.
- The six checked production source files have hashes identical to the SPEECH-005 post-run manifest. No production code, physiology, learning rules, weights, or checkpoint were modified or loaded.

## Not run / blocked

- Natural recovery horizons 0/16/64/128 ms and all physiological probes: **NOT_RUN_RESOURCE**. No reset or state mutation was performed.
- Matched forward replay; training_active, pre-query reward, dwell, plastic flags; first causal divergence; RNG/runtime rollback: **NOT_RUN_RESOURCE**. Static candidate code paths are not causal findings.
- New S006 anchors, live tensor inventory, S006 target rows, and decoder capture from a live SLL invocation: **NOT_RUN_RESOURCE**.
- No tiny S006 organism was instantiated, so no result is claimed for deterministic `c_m=0.1` or for the full organism. Historical S005 data is explicitly segregated from new S006 evidence.

## Causal interpretation

The requested cause remains **undetermined**. Static code shows that training mode, reward timing, plasticity gates, and entropy-driven dwell can differ across routes, but no matched-state forward was executed to identify which changes neural activity or the first divergent operation. The extractor and metric repairs remove diagnostic ambiguity but do not themselves improve generation.

## Next bounded step (for architectural decision)

After the resource preflight permits the same or stricter cap to exceed the previously observed Torch import failure point, run a single tiny model job first: matched C0/C48 baseline and 0/16/64 ms natural recovery, with compact JSONL streaming and strict rollback. Only if it completes within 120 seconds should the architect decide whether to spend a second of the four-job budget on isolated route toggles. This report does **not** start SPEECH-007.

## Evidence index

- `static_api_review.json`, `source_excerpts.md`: static findings and scope.
- `rest_curve.jsonl`, `route_controls.jsonl`, `first_divergence.json`, `rollback_checks.json`: explicit blocked / not-run states.
- `diagnostic_contract.py`, `test_diagnostic_contract.py`, `tests.log`: corrected pure extractor and metric contract.
- `SPEECH-005_historical_correction.*`, `SPEECH-005_historical_target_rows.jsonl`, `metrics.json`: offline historical correction only.
- `source_manifest_before.json`, `source_manifest_after.json`, `git_head_*.txt`, `git_status_*.txt`: source/revision/dirty-tree record.
- `evidence_manifest.json`: SHA-256 and CRC32 for archived members.
