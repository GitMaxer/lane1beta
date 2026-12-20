# SPEECH-024 — continuation of unused generation slots

Goal: finish the original paired free-generation comparison without rerunning captures,
fitting W, changing physiology, changing the corpus, selecting another model, or adding
new slots. This is completion of SPEECH-024, not a new scientific iteration.

## Install

Extract only the files of this overlay into the existing
`reports/speech/ZIWAGO-SPEECH024_lab`. Do not replace existing files. All original
laboratory files, capture outputs, old logs and global markers must remain unchanged.
The overlay pins 72 existing laboratory artifacts, eight capture markers, 12
production sources and two tokenizer assets to the submitted evidence.

In PowerShell, from the project root (adjust only the root if necessary):

```powershell
$root = (Get-Location).Path
$py = Join-Path $root 'reports/speech/.venvs/speech013r_py314/Scripts/python.exe'
$lab = Join-Path $root 'reports/speech/ZIWAGO-SPEECH024_lab'
& $py -I -B (Join-Path $lab 'test_resume024.py')
& $py -I -B (Join-Path $lab 'resume024.py') --root $root --verify-only
```

If all immutable artifacts match and admission is true:

```powershell
& $py -I -B (Join-Path $lab 'resume024.py') --root $root
```

The controller uses the original eight generation slot IDs, not new IDs. It
runs only unused slots, sequentially. Original `runtime024.py`, `route022.py`,
`fit024.py`, `rescore024.py`, frozen/learned heads and corpus are unchanged.
No capture or fit is permitted. No checkpoint, no SLL.learn or Mesh.learn,
no GPU, no production changes.

## Resources and failure semantics

Keep the original limiter: 55% total RAM / 40% available RAM, minimum cap
2,000,000,000 bytes, CPU 40%, parent timeout 120 s, internal deadline 100 s.
The operational admission check requires available RAM >=5,500,000,000
bytes and cap >=2,000,000,000 bytes; preferably start with >=6 GB available.
Do not terminate user applications automatically, change limiter, or alter
system settings. If any resource gate fails before reservation, record
BLOCKED_RESOURCE and stop the session. A later explicit continuation with
sufficient resources is allowed only for a still-unused slot. A protected
model reservation is irrevocable, including a refusal after reservation.
Never remove a marker, change an ID or retry a consumed slot. No auto retry.
After timeout preserve lock and confirm process exit before manual action.
Any other failure stops the session; analyze it before continuing remaining
unused jobs. The old session index and logs are not overwritten.

## Morning/next handoff

The original two arms per slot are `frozen` (ridge) and `learned`
(span__cold_contrast from zero). Each job covers four prompts of its original
split. All six output tokens remain available at every position. No target is
given to free generation.

Run the additional raw summary, including partial results if resource stopped:

```powershell
& $py -I -B (Join-Path $lab 'summarize024_resume.py') --root $root
```

It records exact sequences, first-token accuracy/event support, first-token
six-class margin, first failure, EOS, physical tick costs, and matched-prefix
feature comparisons to teacher-forced captures. These are development results,
not a new untouched language test. Do not select the best seed or width after
looking at evaluation.

Use the original `build_evidence024.py` with the original task ZIP and a new
destination `SPEECH-024_continuation_evidence.zip`. Include old and new results,
new resume index, summary and a NEW decision file (e.g. CONTINUATION_DECISION.md),
not a rewritten original DECISION.md. Report whether the learned arm improves
exact generation and first-token accuracy at matched event coverage, including
gained/lost cases on both seeds and widths. Keep incomplete cells explicit.

## Architect offline result

`audit024_offline.py` independently reads the original evidence ZIP and
reconstructs the saved W metrics from all 320 actual teacher-forced rows.
It also runs position-conditioned two-class diagnostic ridge probes (not
generators), using only fresh train rows, a train mean/RMS scale and ridge
lambda .1. Across four cells, fresh heldout+reserved subject probes:
input 16/28, onset FF 12/28, span 11/28. Verb: input 32/32, onset FF 28/32,
span 23/32. This suggests the first-token problem starts in the existing
input representation, while some verb information is lost downstream.
These small post-hoc diagnostics do not prove a unique cause or authorize
a new learner. No evaluation-based hyperparameter selection.

Do not start SPEECH-025 until the architect has reviewed the free-run results.
