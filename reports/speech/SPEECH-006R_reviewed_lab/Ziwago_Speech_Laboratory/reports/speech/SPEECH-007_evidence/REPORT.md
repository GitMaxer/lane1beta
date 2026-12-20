# SPEECH-007 evidence report

**Result: PARTIAL / BLOCKED.** The resource gate passed twice and the diagnostic path produced partial A1 traces. The required A2 exact replay gate did not run: capture of the first target component raised `TypeError: unsupported evidence value type: function`. Job B is blocked by the task contract and the two-job budget is exhausted. No production code, checkpoint, weights, physiology, or learning rules were changed.

## Status by priority

| Scope | Status | Evidence |
|---|---|---|
| P0 diagnostic tooling | PARTIAL | 23 pure/mock tests pass; py_compile passes. Attempt 1 found a writer/helper signature mismatch; fixed. Attempt 2 exposed callable serialization; a typed callable-reference fix and regression tests were added afterward, but could not be live-retested within the model-job budget. |
| Job A — Unified Forward Investigation | BLOCKED_A2 | A1 train and teacher wrappers were each entered from matching initial fingerprints and each rolled back. Both yielded two authoritative frames. The paths diverged before query/component capture; input q hash, prefix, and position do not match. Component data, A2 exact replay, A3 factors, and target-credit assertion were not captured. |
| Job B — seed 20261207 natural recovery | NOT_RUN_A2_GATE | A2 did not pass. Contract forbids B without A2 PASS. Both permitted model-job launches were consumed by Job A. Recovery, target rows, and free-run are explicitly not measured. |

## Measured route evidence

The experiment used seed `20261206`, case `ho_8_9_10`, C0, CPU-only, one torch thread, no checkpoint load/write, TDR/ngrams/recovery windows off, and refractory-aware dwell default off. Initial fingerprint equality was true. Post-arm rollback was true for the train and teacher wrappers.

The first captured operation sequence differs at sequence 2: train wrapper calls `IntegratedOrganism.modulator_bundle`; teacher wrapper calls `_prepare_language_query`. The train path recorded `training_reward(quality=1.0)`: reward baseline 0→0.05, reward event count 0→1, DA phasic 0→0.05. Teacher wrapper had no reward event in its captured trace. The summary records `input_q_hash_match=false`, `prefix_match=false`, and `position_match=false`; thus A1 does not compare the same forward input. This is a measured wrapper/order mismatch, not proof of a neural forward divergence or its effect on speech.

Partial zonal event counts from both A1 arms (true `ZoneEventFrame.spikes_by_zone`, not `combined_spikes`):

- Tick 1: 64 zonal spikes `[32, 32]`; 32 zonal mesh winners; 0 recurrent winners; mesh activity mass 20.6271.
- Tick 2: 0 zonal spikes `[0, 0]`; 0 zonal winners; 32 recurrent mesh winners; mesh activity mass 14.4419.

These two frames show a real input-driven event followed by recurrent-only mesh activity in the captured partial window. They do not establish token/component alignment because the component capture failed.

## Why the causal result is blocked

Job A attempt 1 reached the model and failed during persistence because the runner passed unsupported `torch_module=` to the architect-supplied `append_record(path, record)` helper. This was fixed, tests passed, and the retry was isolated under fresh filenames. Attempt 2 persisted both A1 arm records, then failed while serializing the component capture with `TypeError: unsupported evidence value type: function`. `component_position_captured` is null and `no_target_credit_assertion` is false. No target component was safely stored. We do not infer what the model would have produced from the missing component fields.

After the two model jobs were consumed, the diagnostic serializer was amended to encode Python functions and bound methods only as a stable `callable_reference` (`module`, `qualname`) marker, without `repr` or closure state. Two pure regression tests were added; all 23 pure/mock tests and py_compile pass. This post-run harness correction is **not live-validated**.

The exact recorded first route mismatch is preserved in `summary/first_divergence.json`. It marks the first **captured operation-order difference**, not the first divergent neural state.

## Resource and reproducibility

Both preflights passed with exact source manifest verification (144/144 checked), dataset SHA-256 `c4f3577e09f38e6c6803070d212bc04b881c801795c442542e0e44a5b47a3a3c`, and exact BA44 asset hashes. Attempt 1 safe cap was 3,401,023,488 bytes; attempt 2 safe cap was 2,821,029,888 bytes. Limited-run logs report about 1.01 GB peak for each. Existing caps were preserved: RAM 55%, free-RAM 40%, CPU 40%, minimum cap 2,000,000,000 bytes; 120 s watchdog and 112 s internal budget. Total model-job starts: 2/2.

The evidence package includes both preflights, resource logs, append-only launch ledger, raw route JSONL, partial/final summaries, tensor serialization smoke, source hash manifest, task contract, diagnostic harness, pure test logs, and a compact diagnostic diff. It excludes checkpoints, the corpus, and production source copies. The reviewed lab revision was `df89d8169a48a15cf4a89db3bf16c69ca9406140`.

## Next causal step

No production architecture fix is established. The next candidate is to test a shared pre-component forward where training credit is separated from the query/physical forward, because the only measured route-order difference is a pre-query reward/DA update and the two wrappers reached non-matching q/prefix/position. First live-validate the post-run callable serializer with a newly authorized Job A budget and require exact matched inputs before interpreting replay. Keep Job B gated on A2 PASS. No SPEECH-008 was started.
