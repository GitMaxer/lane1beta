# SPEECH-013R — isolated bootstrap repair / G3.6

## Authorization and scientific scope
S013 is BLOCKED_HARNESS_BEFORE_TORCH_INIT / NO_MODEL_FORWARD. No runtime scientific result was obtained. This is a new, explicitly architect-authorized **one-slot** task, not a retry within the exhausted S013 ledger. Preserve the old S013 evidence untouched. The full scientific protocol is the unchanged `SPEECH_013_CODEX.md`; this document supersedes its launch, naming, and evidence instructions only. No S014. Do not select or promote any model based on offline results.

Use the original runtime seeds 20261900 and 20261901, the original 16 train and 16 held-out examples per seed, 16 batch steps at L2 budget .008 and total path cap .128, production alpha=.15; Frozen/R_geometry/Z_geometry priority, joint_CE/joint_geometry optional only within the internal deadline. Preserve fixed Z or R per arm, E/T/W0 and topology, train-only calibration and refit, final-frame SLL readout after four physical ticks. Keep the original +2/16 correct and >=1e-4 NLL screening criterion on both seeds; equal path comparison needed for Z versus R. Unconditional accuracy counts eventless predictions as incorrect; NLL only on eventful support. Geometry undefined at zero activity is null. A valid partial result is preferable to a failed or repeated run. Exact sensitivities remain research-only, no full organism, checkpoint, SLL.learn, Mesh.learn, production or physiology changes. Default normalization VJP OFF. No tuning on held-out.

## Corrected package
Extract the new ZIP in a fresh directory, e.g. `reports/speech/SPEECH-013R_reviewed_lab`. It includes original task archive, unchanged numerical code, 17 pinned dependency files across S011/S012/S010R, pinned Windows limiter, corrected runner and launcher. The 17 count includes S011 launcher and the 16 actually imported stage-module records (identical helper files may occur in multiple stages). Do not merge directories or copy modules from earlier attempts; no old output or ledger is included. `MANIFEST_013R.json` covers every package file except itself. The original task archive and manifest are also retained for separate validation.

Repairs: common `bootstrap_runtime` for preflight and protected run, isolated child `-I -B`, stage-local import cache clearing and origin/SHA checks of every loaded sibling, fixed S012 ActualBackend constructor (removed excess W positional argument), nonfinite rejection JSON-safe, eventless accuracy and reset scoring, checkpoint geometry, separate A gate vs deadline state. These are instrumentation repairs, not a changed learning algorithm. Snapshot executable Python sources and record hashes before ledger creation. Actual model import remains inside limiter. The old executed S013 runner hash is unknown and must stay unknown. Do not retroactively label the repaired source as that executed source.

## Before consuming one slot
1. Verify `MANIFEST_013R.json` and source pins. Use the same Windows Python interpreter and installed dependencies as prior successful jobs. If isolated mode cannot resolve site-packages, STOP before model-job and report; do not bypass the import gate. Run the provided launcher with `--preflight-only` first. It verifies all pins, calls the exact shared pre-Torch bootstrap in an isolated child, tests all 27 cases including actual S012 constructor binding with mocked forward, compile/static checks, and resource cap. No Torch import or model construction in preflight. Preflight can be repeated if no ledger or model-job directory was created.
2. From PowerShell, with current directory the extracted lab, use explicit project root (replace path if necessary):

```powershell
python .\launch_speech013.py --project-root "C:\Users\yarma\Desktop\Ziwago18" --preflight-only
```

3. If all checks pass and resource cap >=2e9 bytes, execute exactly once:

```powershell
python .\launch_speech013.py --project-root "C:\Users\yarma\Desktop\Ziwago18"
```

Launcher repeats preflight, snapshots source and hashes, consumes one slot, uses existing Windows Job Object limiter 55% total RAM / 40% available / 40% CPU, one Torch thread, 120s external watchdog, runner internal 100s (stricter than original 105s). CUDA availability is not a guard; actual device and initialization are checked. If any preflight fails, do not launch. No retry after slot consumption, even if early failure. No manual runner or unprotected model smoke. `-I` ignores user-site dependencies: a clean bootstrap failure is a preflight blocker, not justification to remove the gate. If any missing dependency is installed before preflight retry, record it; don't change production.

## Evidence
Return `SPEECH-013R_evidence.zip` with report, new ledger/commands, preflight, bootstrap stdout, test logs, execution source hashes and source snapshot, actual cases JSONL, resource logs, derived verdict and SHA manifest. Preserve original raw rows; classify every unmeasured arm NOT_RUN/INCOMPLETE, not zero. Report any mismatch between archived and executed bytes. Do not reuse S013's failed-only evidence builder. Exit code 0 alone is not scientific PASS. Report A forward/FD/control status, R/Z matched budget and fixed W0 held-out metrics on each seed separately, optional arm statuses and any source changes. Note refit not fixed-head learning, supervised exact-gradient task not speech or live local rule. If preflight blocked, package its logs and no-slot status. No S014.
