# SPEECH-016 Evidence Report

**Status: `BLOCKED_HARNESS_BEFORE_MODEL_INIT`**  
**Scientific result: not obtained.** The one authorized model-job launch was consumed by a launcher/bootstrap argument mismatch before Torch or a model was initialized. The slot was not retried.

## Protocol and preflight

- The package manifest and exact `runtime_plan.json` were verified. The runtime plan SHA-256 is `a791adb6c62fb078defc4ad661f2c20bba4212f63c34371361fc5538370f35fd`; input task archive SHA-256 is `61697fc0b8e86a901cad7799d77868cf0c52a6f67efeb232f3215b5210e14597`.
- The isolated interpreter was Python 3.14.6 at `reports/speech/.venvs/speech013r_py314/Scripts/python.exe`. The verified limiter SHA-256 is `e3ea714399b1fbcd56e6a2814d55ed55e9a72e3043951d62b9b3af09512a6ee7`.
- Actual import/API bootstrap and source pins passed. Torch was not imported during preflight. The static unresolved-name check passed.
- The SPEECH-016 and inherited checks passed: **84 tests total** (24 new runner/protocol tests and 60 inherited tests).
- Full four-seed mock orchestration passed with the frozen plan: seeds `20262500–20262503`, Frozen and Diagonal Legacy, 32 train and 32 held-out rows per seed, 16 minibatches per seed, batch size 8, checkpoints `[0, 8, 16]`. Mock controls also rejected partial/stale completion and replay errors. These are harness controls, not model-quality measurements.
- Resource preflight passed. At launch it reported total RAM `17,111,343,104` bytes, available RAM `6,001,274,880` bytes, and a protected Job Object cap of `2,400,509,952` bytes. The launch used RAM limits 55% total / 40% available, CPU cap 40%, and watchdog 120 seconds; no limits were raised.

## Authorized model-job attempt

Exactly one protected launch was made. It exited with return code 2 immediately. The launcher passed `--s012-deps`, `--s011-deps`, and `--s010r-deps` to `bootstrap_speech016.py`; the bootstrap parser accepts `--project-root`, one execution mode, and its output options, but does not define those three dependency flags. The parser therefore rejected the command before entering `--model-job`.

Evidence confirms the failure occurred before model initialization: peak process memory recorded by the limiter was approximately `0.03 GB`; `cases.jsonl` was not created; the preflight had `torch_imported=false`. No model forward, SLL learning call, training minibatch, or held-out evaluation occurred. The ledger records `attempt_count=1`, `model_slot_consumed=true`, `retry_allowed=false`, status `FAILED_NO_RETRY`.

## Scientific interpretation

There is no SPEECH-016 runtime comparison and no result for native language-credit generalization. Frozen versus Diagonal Legacy, skill acquisition, held-out quality, and runtime resource cost remain **not measured**. The successful mock and offline results do not answer those questions. No claim about useful speech or acquisition is warranted.

## Integrity and next corrective action

Production hashes after the attempt match the pinned values: `moe_cortex.py` `491adf2654d8a3ed27e5bc0e41b8dc8f40de91f3a3095164c727cc4628b47231`; `spiking_language.py` `ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4`. Production code, checkpoint, physiology, event gates, Mesh learning rules, and Normalization VJP were not changed.

The harness defect is localized to `launch_speech016.py`: its model command includes three dependency arguments unsupported by the current bootstrap parser. The smallest repair is to remove those unused flags (the bootstrap already resolves the pinned nested dependencies) or add explicit, validated parser options if they are truly required. Do not treat this report as authorization for another model launch; the SPEECH-016 slot is spent and no retry was performed.

## Artifacts

- `output/preflight_latest.json`: bootstrap, package/source hashes, resource gate, test and mock summaries.
- `output/mock_orchestration_20261208T142809_896062Z.jsonl`: terminal four-seed mock orchestration trace.
- `output/prelaunch_tests_20261208T142809_896062Z.log` and `output/prelaunch_mock_20261208T142809_896062Z.log`: launch-gate logs.
- `output/launch_ledger.json`, `output/launch_command.txt`, and `output/model_job_01/limited_run.log`: one-shot launch record and limiter evidence.
- `output/model_job_01/child_stdout.log`: bootstrap's exact argparse rejection.
- No model `cases.jsonl` or model-generated rescore exists because the model job never started.
