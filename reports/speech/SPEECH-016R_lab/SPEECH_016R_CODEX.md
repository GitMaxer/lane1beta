# SPEECH-016R — authorized repair of the SPEECH-016 launch boundary

## Decision and scope
S016 used one protected launch; its bootstrap rejected three unknown options before Torch/model init. No scientific result. Keep its original ledger and evidence immutable. S016R authorizes exactly one NEW protected CPU model-job in a fresh laboratory; no retries. The scientific specification remains `SPEECH_016_CODEX.md`, and the original frozen plan is byte-identical (SHA-256 `a791adb6c62fb078defc4ad661f2c20bba4212f63c34371361fc5538370f35fd`). No new seed selection, no budget/threshold changes. No SPEECH-017.

## Package and repair
Use this complete package, not an overlay on S016. Extract its single root `SPEECH-016R_lab` directly under `<project-root>/reports/speech/`. Use the existing isolated Python 3.14.6 environment `.venvs/speech013r_py314/Scripts/python.exe`. Do not install/update packages or modify production. No old `output`, slot ledger, or job directory may be reused. `prior_failure/` is historical evidence only.

The original task archive, nested S015R archive, original MANIFEST.json and exact scientific inputs remain unchanged. `S016R_PACKAGE_MANIFEST.json` additionally pins every delivered file except itself. The repaired launcher creates a single protected command, validates its actual child argv through the same parser and shared pre-Torch runtime via `--validate-command-only`, then reuses that validated command at launch. Dry-run is Torch-free and cannot call model dispatch. Unrecognized or abbreviated arguments, incompatible modes, missing model output, stale slot, invalid pins or unexpected output cause fail-closed preflight. The three invalid dependency flags are removed; the bootstrap resolves the same pinned nested dependencies internally. The outer limiter, Windows-only check, CPU and RAM thresholds, watchdog and single-slot logic are unchanged. The only runner change is a reporting boolean `quality_evaluated` derived from completed real comparisons; mock remains false. Evidence builder emits S016R names and omits any stale generated SHA256_MANIFEST.json. The original task name S016 remains in scientific schema and inherited source names on purpose.

## Commands (PowerShell)
From project root, after extracting and checking archive SHA and every repair manifest entry:

```powershell
$root = (Get-Location).Path
$py = Join-Path $root 'reports/speech/.venvs/speech013r_py314/Scripts/python.exe'
$lab = Join-Path $root 'reports/speech/SPEECH-016R_lab'
& $py -I -B (Join-Path $lab 'launch_speech016.py') --project-root $root --preflight-only
```

Require status PASS, 90 actual tests (30 S016R + 60 inherited), all four mock seeds, static and origin checks, unchanged pins and `protected_command_validation.status=PASS`, `model_started=false`, `torch_imported=false`. Validation log must show exact plan SHA. Confirm no `output/model_job_01`, no `output/launch_ledger.json`, and resource cap >= 2,000,000,000 B. If any failure, stop and archive; do not relax constraints or manually bypass launcher. No actual model may be started outside protected launcher.

Only after preflight PASS:

```powershell
& $py -I -B (Join-Path $lab 'launch_speech016.py') --project-root $root
```

Launcher repeats preflight. Its actual command must exactly equal the validated command (without dry-run flag). Keep 55% total/40% available RAM, 40% CPU, min cap 2 GB, CUDA hidden, one Torch thread, 100 s internal deadline (6 s reserve), external watchdog 120 s. Exactly one authorized slot. No replacement samples/seed, no deadline or resource extension, no manual retry. Record partial outcomes truthfully.

## Scientific acceptance unchanged
Frozen and Diagonal Legacy. Fixed seeds 20262500..20262503, 32 train and 32 held-out examples each, 16 minibatches of eight, checkpoint 0/8/16. 512 actual native training credit captures plus controls; real SLL.learn capture, no reference substitution, no additional /4. Four physical ticks, one final decoder frame, denominator 4. Only Z experimentally changes; E/T/W0/R frozen. No production modification, no full organism/checkpoint, VJP OFF. Complete all four seeds if resource/deadline permit. NLL gain >=.005 and no net loss of correct predictions on each seed; >=4 more correct of 32 for eligible seeds (headroom>=4); minimum two eligible seeds and all eligible pass for replicated acquisition. Do not equate protocol completion to scientific PASS. No speech claim.

## Evidence
If model `cases.jsonl` exists, independently rescore immutable raw records (even when partial):

```powershell
& $py -I -B (Join-Path $lab 'rescore_speech016.py') --cases (Join-Path $lab 'output/model_job_01/cases.jsonl') --output (Join-Path $lab 'output/independent_rescore.json')
```

Preserve original terminal/ledger and any discrepancies. If no model JSONL, record NOT_RUN, not an invented rescore. Save exact executed sources, validated/protected argv, preflight/tests/mock logs, resource/child logs, native captures, batch/checkpoint/raw-score records, independent rescore and REPORT.md. Mock rescore is not model evidence. The architect's mock rescore verifies per-seed completeness but intentionally remains PARTIAL overall: mock has no real job terminal and actual seed comparisons. Do not convert mock metrics to quality results. No venv/checkpoint payload. Build evidence using provided script:

```powershell
& $py -I -B (Join-Path $lab 'build_evidence.py') --lab $lab --output (Join-Path $root 'reports/speech/SPEECH-016R_evidence.zip')
```

## Architect validation (Linux, NumPy only)
90 tests passed; all 67 Python sources compiled; static checker returned no unresolved names in seven checked files. Actual shared pre-Torch command validation passed using the pinned production source copies from prior reviewed portable bundle. Four-seed mock returned PASS with 3,069 records, 512 simulated captures, 2,952 distinct replay IDs and 10,272 distinct tick IDs. Actual launcher dry command path verified in Linux with its interpreter path bound to the local interpreter ONLY for the pure test; no Windows limiter, RAM gate or live Torch model was run. Retain all original Windows safety constraints. See `REVIEW_VALIDATION.json` and `REVIEW_TESTS.log`. No measured runtime scientific result exists yet.
