# SPEECH-015R — Language-Credit Zonal Eligibility: numerical gate repair

## Decision and authorization
S015 remains PARTIAL. The native SLL→Mesh route executed on two seeds, but the
predeclared strict absolute gate stopped it. Offline reconstruction is not a
retroactive PASS. No comparative training occurred. Exactly ONE new protected CPU
model-job is authorized for S015R, in a NEW lab directory; no retry. Preserve S015
archive and output unchanged. Do not start SPEECH-016.

## Scientific protocol
Original SPEECH_015_CODEX.md is retained and applies, except the following narrow
predeclared numerical/diagnostic changes. Same seeds 20262300 and 20262301, same
16+16 sequences, alpha=.15, rho=.70, 16 proposals of norm .008, target path .128,
same fixed chemistry, decoder E/T/W0 and R frozen, no target in forward. Primary
Frozen, Exact CE, Diagonal Legacy. No optional arms in supplied runner.
Use REAL captured SLL credit from current disposable branch, not the reference
vector. Preserve the final frame/4 tick/denominator=4 and all existing guards.
Do not divide captured raw credit again. No production changes, checkpoint,
full organism, VJP promotion, or live dense sensitivity.

## Prospective numerical acceptance (only S015R)
For actual a and float64 reference b:
- retain original shape, finite, tick IDs, counts, denominator, loss/chemistry,
  topology and forward checks;
- per component |a_i-b_i| <= 2e-7 + 2e-4*|b_i|;
- additionally ||a-b||_2/||b||_2 <= 2e-4 when ||b||_2 > 1e-12;
- near-zero reference norm <= 1e-12: absolute tolerance 2e-7 only, as previously;
- nonfinite comparison fails closed. Do not tune tolerance or substitute expected
  for actual, do not relax any other gate. Record both vectors, errors, old absolute
  verdict and new componentwise/relative verdict for each capture, including failures.
- preserve zero-credit and recurrent-only controls; explicitly check disposable
  E/T/W/Z/R unchanged for eventless. Do not commit update if frozen weights differ.
- mark branch COMPLETE only with 16 accepted steps, checkpoints 0/4/8/16, endpoint
  reset PASS and matched path. Partial states are not scientific endpoint results.

The old threshold was not magnitude-aware; the observed errors are compatible with
float32 calculations, not a proof of every capture. Keep quality threshold NLL
gain >=.005 and no accuracy loss, acquisition >=2 additional correct where baseline
has >=2 errors. Seed 20262300 was 16/16 in S015; if reproduced, acquisition is
NOT_TESTABLE for that seed, no two-seed acquisition claim. Do not replace seeds.

## Installation and launch
Extract the supplied ZIP to a NEW directory so SPEECH-015R_lab is a direct child
of <project-root>/reports/speech. No output/ledger from S015 is included or reused.
Do not rename the internal runner filenames (compatibility with the verified
bootstrap). Use the existing .venvs/speech013r_py314/Scripts/python.exe. Keep -I -B.
Verify S015R_PACKAGE_MANIFEST.json, then use the same supplied launcher:
```
$root = (Get-Location).Path   # set cwd to actual Ziwago project root first
$py = Join-Path $root 'reports/speech/.venvs/speech013r_py314/Scripts/python.exe'
$run = Join-Path $root 'reports/speech/SPEECH-015R_lab/launch_speech015.py'
& $py -I -B $run --project-root $root --preflight-only
```
Only after successful full bootstrap, all regression tests, complete mock
orchestration, hashes, source pins, and resource preflight, execute:
```
& $py -I -B $run --project-root $root
```
No direct model-job invocation. Same verified Windows limiter, 55% total/40% free
RAM, 40% CPU, min 2e9 bytes, one Torch thread, 120s external watchdog,
100s internal deadline, CUDA hidden and uninitialized, CPU tensors. Preserve
incremental evidence if time runs out; do not extend budget or retry.
Full preflight must run on Windows in target venv; architect Linux tests are not
a substitute.

## Evidence
Supply SPEECH-015R_evidence.zip with actual REPORT, raw JSONL, preflight/test/mock
logs, ledger, source snapshots/hashes, diagnostics, comparisons, thresholds,
checkpoint curves and per-example transitions. Do not reuse S015 posthoc summary as
S015R result. Exclude checkpoint/venv. Use provided build_evidence.py only after
writing fresh REPORT; manifest records real ledger and terminal status. Do not
start S016.
