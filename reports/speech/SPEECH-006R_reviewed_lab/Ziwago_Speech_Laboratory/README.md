# READ REVIEW.md FIRST — independent SPEECH-006R revision

The original README follows for provenance. Its statements about BA44 placeholders are superseded by REVIEW.md: the exact assets are now restored. No model job was run.

# Ziwago Speech Laboratory — SPEECH-006R

Offline handoff for independent, CPU-side architectural research. No checkpoint, raw learned tensor dump, credentials, personal corpus, `.git`, environment file, virtual environment, cache, or wheel is included.

## Contents and provenance

- The complete current `ziwago/` Python package tree (all package `.py` files), plus the small set of top-level trainer/test sources required by the tiny fixture import closure.
- SPEECH-002 synthetic fixture/data, the single S004 synthetic seed manifest consumed by the S005 runner, S003/S004/S005 diagnostic harnesses, S006R contract/tests, and `run_recovery.py`.
- Current non-corpus config/rule assets. Two UD EWT-derived BA44 tables are excluded; schema-compatible zero-data placeholders are included so imports work. The pinned source hashes and public source-dataset hash are recorded in `asset_manifest.json`; exact Windows-path parity requires the researcher to supply matching assets locally. `run_recovery.py` refuses the placeholder variant by default; `--allow-synthetic-assets` permits a clearly non-parity run.
- Absolute workstation paths in two copied source/config files are changed to relative `data/...` placeholders and are identified in `source_manifest.json`.

The only packaged text data is `reports/speech/SPEECH-002/tiny_dataset.json`, schema `ziwago.speech_002.synthetic_order_mapping.v1`. The included S004 JSON is a compact synthetic run result required by S005; it contains metrics/fingerprints, not checkpoint tensors.

## Environment

`environment_manifest.json` records installed versions read through package metadata without importing PyTorch. The source machine is Windows/Python 3.14.6; this handoff is not an exact cross-platform replay. Install the listed pure dependencies, then choose a CPU-compatible PyTorch build for the receiving OS/Python and record its exact version. No dependency installation was performed during packaging.

## Checks

```text
python reports/speech/SPEECH-006R/test_diagnostic_contract.py
python -m py_compile reports/speech/SPEECH-006R/diagnostic_contract.py reports/speech/SPEECH-006R/test_diagnostic_contract.py reports/speech/SPEECH-006R/run_recovery.py
```

## Optional one-job recovery experiment

Only after a separate read-only RAM preflight and the receiving environment's resource gate pass. Do not run on the packaging machine based on the SPEECH-006R failed gate. On Windows, use the bundled Job Object limiter, CPU one Torch thread, and the task's unchanged limits:

```powershell
python tools/limited_run.py --ram-pct 55 --ram-free-pct 40 --cpu-pct 40 --log reports/speech/SPEECH-006R/limited_run.log -- python reports/speech/SPEECH-006R/run_recovery.py --wall-budget-seconds 112 --output reports/speech/SPEECH-006R/recovery.jsonl
```

The runner is fixed to seed `20261206`, held-out case `ho_8_9_10`, C0→C48 (48 target attempts), then one continuous zero-input living tick path with measured 0/16/64/128 ms checkpoints. It writes compact append-only JSONL and no tensor snapshots. It uses `IntegratedOrganism.tick(..., token_event=False)` and labels this path `ZERO_INPUT_LIVING_TICK`; it is not passive sleep. It does not run route-factor toggles or free-run. Do not execute it until the hash-pinned BA44 assets are available or the explicit synthetic-asset deviation is accepted.

## Limits

- The local SPEECH-006R job gate failed at a 1.51 GB cap; no model job was run. The bundle does not assert recovery, speech quality, or cross-platform exactness.
- The S005 weight inventory is selected-path coverage, not a proof over all dynamic/learned leaves. The recovery JSONL records this scope; an architect must reject any event-observed result if the durable-state inventory is incomplete or a weight/memory hash changes.
- Do not save or export snapshots/checkpoints. The included harness is source only and is not evidence that the remote experiment ran.
