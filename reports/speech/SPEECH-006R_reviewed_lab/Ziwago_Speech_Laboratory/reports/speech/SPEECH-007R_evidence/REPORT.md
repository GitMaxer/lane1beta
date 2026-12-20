# SPEECH-007R evidence report

**Status: BLOCKED_BEFORE_MODEL_INIT.** The one authorized model-job was launched through the supplied Windows launcher and limiter, but the diagnostic runner aborted at its CPU-only guard before constructing the organism. The single-job slot is consumed. No retry was made.

## Results

- Input package SHA-256: `3a6ee11e498a9cee1fb4de724f987205eb957d29744c29fd74962a78fd8909fc`; ZIP integrity check passed. All 10 entries matched the supplied `MANIFEST.json` hashes.
- Supplied pure/mock tests: **20/20 passed**. Python compilation: **PASS**.
- API compatibility checked statically against the reviewed-lab source: `_language_token_components` accepts the runner's required fields and returns the expected four values; `SpikingLanguageLoop.step` accepts `target_token`, `learn`, and `cortical_step`, returning `(scores, cortical_out)`; `IntegratedOrganism.present` supports the observed dwell/plasticity arguments; train/teacher wrappers and S005 snapshot APIs match. No production import was performed during this check.
- The S007 correction's SHA-256 exactly matches the preserved raw `route_controls_attempt2.jsonl`. It confirms equal q, empty prefix, and position 0; exact agreement of both prepared spike/Mesh frame streams; RNG and selected-weight fingerprints match while whole-runtime and physiology fingerprints differ. The earlier mismatch conclusion was therefore an interpretation error, corrected in this task's source evidence.
- Manual and launcher resource preflights passed. The launcher preflight measured safe process cap **2,718,679,040 bytes** (RAM 55%, available RAM 40%, CPU 40%, required minimum 2,000,000,000); source manifest **144/144 exact**, dataset and both pinned BA44 assets exact; `torch_imported=false`.
- Existing limiter was verified to accept `--min-cap-bytes`, enforce `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, memory cap, and hard CPU cap. The exact launcher command and one-slot ledger are retained.

## Why the live run stopped

The launcher set `CUDA_VISIBLE_DEVICES=''` and invoked the checked limiter. The runner imported Torch inside that protected job and immediately evaluated `torch.cuda.is_available()`. It returned true, triggering `RuntimeError: CPU-only gate` at `run_speech007r.py:237`. The job exited in **2.94 s**, return code **1**, with measured peak memory **0.96 GB** under the **2.72 GB** cap. No `S2.make_core`, model construction, forward, or replay occurred. This is a runtime device-visibility gate failure; it is not evidence about spikes, Mesh, training, or generation.

## Status of causal stages

| Stage | Status |
|---|---|
| Package, tests, static API, limiter | PASS |
| Resource/source preflight | PASS |
| Sole protected model-job | BLOCKED at CPU-only guard, before core construction |
| Native A1, replay A2, factor A3 | NOT_RUN |
| Recovery, generation, checkpoint changes | NOT_RUN / prohibited by this task |

No production code, physiology, learning rules, weights, or checkpoint were changed. No model result was inferred from the prior S007 frames. No SPEECH-008 was started.

## Next decision

This task does not authorize another model-job, so no rerun was attempted. Before a future one-slot authorization, resolve why the checked Windows Torch build reports CUDA available when the launcher sets an empty `CUDA_VISIBLE_DEVICES`; alternatively revise the diagnostic-only device guard to prove all model tensors stay on CPU, but only after explicit review of the launcher/runtime contract. The task budget does not permit spending this slot on an unprotected probe.
