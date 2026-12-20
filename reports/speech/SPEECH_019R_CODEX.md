# SPEECH-019R — G3.12 Zonal Fusion / Forward Capacity Audit (bootstrap repair)

## Authorization and scientific scope

S019 is RUNTIME_BLOCKED_BEFORE_FIRST_FORWARD / MODEL_SLOT_CONSUMED_NO_RETRY. The actual child had two raw rows (job_start, job_terminal), zero forwards, no Torch import. Do not retry S019 or delete any old ledger/marker. S018R results remain unchanged. This package authorizes **one new protected model invocation**, under the distinct SPEECH-019R marker only. No scientific parameters or gates change. Read original `SPEECH_019_CODEX.md` for the scientific protocol; the launch/entry/marker instructions in this repair document supersede the corresponding original instructions. S019's 26 manifest members are byte-identical. `runtime_plan019.json` SHA-256 `378c4777fb1e6ea73d6e1b22ea75a8193e0b5672a42f7afc35e782e07aeaef5e`; split plan SHA-256 `53a94de0137631a75df56237c91c1982a28e3edc1a5770ffc3ed684de58cc018`. Seeds 20263100/20263101, 3 modes, 64/64/64 examples, 2400 forward trials, zero learning updates, alpha .15, rho .70, no checkpoint or full organism. All science modules (including rescore019.py) unchanged.

## Repair and validation

The executed S019 model entry ran `pre_torch_contract()` and then S018R `prepare_model_runtime()`, reentering the inherited import chain. The dry path ran only the former and could not expose the failure. The cached `representation_probe` from S016R was rejected on S014 origin check. Fix: `prepare_once()` calls the exact pinned S018R `prepare_pre_torch()` once, returns both the verified S019R contract and prepared seven-element tuple. `initialize_prepared_cpu()` reproduces the pinned S018R post-preparation CPU continuation using that tuple, does not call another bootstrap, imports Torch only inside the protected model path, sets one thread, checks no CUDA initialization, checks actual CPU tensor and production paths/pins. The one-shot preparation guard rejects accidental repeat within a process. Do not clear sys.modules or weaken path checks. S018R bootstrap SHA `78dd75bae0ebd448879cd40b4bae78d69f4997dd3daf99e39c3fbb4b453e6b0f` pinned to executed archive and original S018R package. Dry-run uses the same `prepare_once` as the real child and same child argv (except validation flag), same destination path without creating it, distinct limiter log. Compare source hash maps from imports-only/dry; actual child checks map digest against reserved ticket before Torch. Snapshot source files including manifests and plans. Preserve previous S018R and S019 reservation and claim files; S019 marker SHA pins from archived copies. Local static/compile checks included.

## Exact integration commands (PowerShell)

Unpack into a fresh `reports/speech/SPEECH-019R_lab` directory, alongside existing verified S018R/S017/S016R labs. Do not modify previous lab paths, source, environment, output, or markers. Verify `S019R_MANIFEST.json` and original `S019_MANIFEST.json` before any launch. Use provided bootstrap, launcher, tests and builder, no adaptation necessary unless a preflight failure is reported to architect. Set `$root` to actual Ziwago18 project root; `$py` and `$lab` accordingly:

```powershell
$root = (Get-Location).Path
$py = Join-Path $root 'reports/speech/.venvs/speech013r_py314/Scripts/python.exe'
$lab = Join-Path $root 'reports/speech/SPEECH-019R_lab'
& $py -I -B (Join-Path $lab 'launch_speech019.py') --project-root $root --preflight-only
```

Preflight must pass 140 inherited + 16 local = 156 tests (10 original and 6 new), all source/API pins, local static checks, actual inherited pre-Torch chain, paired 2400-forward mock, independent strict mock rescore. Protected command validation must show `PASS`, `model_started=false`, `torch_imported=false`, `result.inherited_prepare_calls=1`, exact child argv modulo validation flag, identical `source_hashes` to imports-only, no model output or slot. Check RAM gate before and after checks and before reserving. If any gate fails do not launch model; preserve all logs and return evidence. Existing isolated Python 3.14.6; no dependency changes. CPU cap 40%, RAM min(55% total, 40% available) >=2,000,000,000 bytes; CUDA_VISIBLE_DEVICES=-1, 1 Torch thread, 120s external watchdog and 100s internal deadline unchanged.

Only after PASS:

```powershell
& $py -I -B (Join-Path $lab 'launch_speech019.py') --project-root $root --run-model
```

Exactly one protected model invocation, irrespective of how early it fails; no retries. New `reports/speech/.model_slots/SPEECH-019R.json` and child claim are immutable. Old S019/S018R markers must remain unchanged, no alternate ledger/output. If resource gate blocks before reservation, no model invocation, report and preserve log. In real raw JSONL require `pre_torch_boundary` PASS, one inherited preparation, source hashes and `torch_imported=false` before runtime. Only then actual Mesh/SLL forward. Neither SLL.learn nor Mesh.learn permitted. Production pins and no CUDA initialization verified before/after. Do not fill missing rows, change tolerances, choose a new seed, edit science, or interpret mock as real results.

After job (even if partial), run independent rescore in fresh Torch-free process with saved raw JSONL, if present:

```powershell
& $py -I -B (Join-Path $lab 'bootstrap_speech019.py') --project-root $root --rescore-only --raw-jsonl (Join-Path $lab 'output/model_job_01/cases.jsonl') --rescore-output (Join-Path $lab 'output/independent_rescore.json')
& $py -I -B (Join-Path $lab 'build_evidence019.py')
```

Write final report before building evidence. Report all geometry screens, readout screens, reset/support, per-mode and common-head metrics and limitations from original spec. If incomplete, preserve raw and actual rescore failure; no retry. Include exact executed source snapshots, new/old marker records, ledger, logs, raw, independent rescore, archive and package pins, source map at boundary, report. Deliver SPEECH-019R_evidence.zip. SPEECH-020 not authorized.

## Architect checks / limits

CRC and 120 evidence entries verified; external report identical; two-row model trace verified. Original science package 26 pinned members unchanged. Locally 16/16 tests passed under Linux Python 3.13.5 `-I -B`, no Torch. Actual coordinator entry tested with mocked inherited/CPU boundaries, exact pinned MoE source used for AST patch check; 2400 mock forward/rescore through unchanged core. 19 Python source files compile and no unresolved global references in local check. Full actual Windows chain, 140 inherited suite, Windows limiter and model job not tested by architect. Archived Windows mock trace independently diagnosed under Linux: strict summary equality first fails on 1.11e-16 rounding; diagnostic-only summary float comparison at abs/rel 1e-12 passes all 2400 forwards (4 differing summary floats, max 1.11e-16). Original rescore and all scientific tolerances unchanged. This is not a real model result.
