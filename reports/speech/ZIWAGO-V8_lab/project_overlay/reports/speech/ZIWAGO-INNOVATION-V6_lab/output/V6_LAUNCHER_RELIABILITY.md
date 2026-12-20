# V6 launcher reliability correction

**Scope:** disposable V6 lab only. Production source, weights and checkpoints were not changed.

## Findings and corrections

1. The model child can have an intermediate same-command Python process between itself and `tools/limited_run.py`. The previous guard inspected only the immediate parent, so it rejected a correctly limited process. `run_v6.py` now searches up to eight ancestors for the limiter command with exactly `--ram-pct 13 --cpu-pct 30`, then still requires `IsProcessInJob` to confirm that the current process is inside a Windows Job Object.
2. The launcher's outer 1500-second `subprocess.run` watchdog was not caught on the model path. `launch_v6.py` now retains any partial stdout/stderr, writes a terminal `watchdog_timeout` ledger record, records `slot_consumed=true` and `retry_allowed=false`, and records whether the model child wrote `child_started.json`. Process-creation exceptions are also recorded as terminal `launch_error` with the reservation consumed and retry disabled. The partial launcher-output path is durably included in the terminal ledger row; a failure to write that artifact is itself recorded. The limiter's Job Object has `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, so termination of the limiter closes the job and terminates assigned descendants.

## Verification

- After the ancestry correction the first formal run passed 40/40. A later process-creation error regression raised the suite to **41/41 PASS**, zero failures/errors/skips; py_compile PASS; `torch_imported=false`. Limited-run peak: **0.57 GB**.
- Timeout conversion regression: verifies partial byte stdout/stderr, `watchdog_timeout`, null return code, and retry prohibition without spawning a model.
- Validate-only lifecycle probe: **2/2 PASS**, `model_started=false`, `torch_imported=false`, no slot/output created.
- Current `run_v6.py` SHA-256: `48b24661ab45d8011b7e6883665452085d98a04ee1725059a5737aa59c484b61`.
- Current `launch_v6.py` SHA-256: `4fab18eee871d766b11d0059a4849e7223cfcf79e439ebf42e4573f2c538942c`.
- Current `test_v6_runtime.py` SHA-256: `a19df8b2dce57fecc403aae9b3c42368d6593a405c0a9507c627970065b40e01`.
- Formal test record: `v6_harness_tests.json` (41/41, completed 04:01:25Z); launcher test log: `v6_harness_formal_20261211_0403.log`; latest validate-only record `validation_probes/20261211_040143_result.json`.
- Independent no-Torch reconciliation: `v6_protection_state_audit.json` (`PASS_PROTECTION_STATE_RECONCILED`); it matched the harness and current runner hash, found no numeric job slots or child-start sentinel, and confirmed the 03:43 resource gate remains closed.

The earlier formal attempt that exposed the ancestry mismatch is preserved as `v6_harness_formal_20261211_0340.log`. An initial malformed invocation stopped before starting its child; no model slot was involved.

## Current limit

The scientific model gate remains closed. The 03:43:38Z light reading measured 5,072,949,248 bytes available RAM, below the required 5,500,000,000 bytes; the calculated cap was 2,029,179,699 bytes, disk free 20,755,619,840 bytes, CPU 2.3%. No full preflight, model initialization, Torch import, reservation, or slot use occurred. See `resource_checks/light_20261211_034338.json`.
