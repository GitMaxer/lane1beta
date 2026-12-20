# ZIWAGO INNOVATION BUNDLE v1.0 — Blocks I–VI

Final cumulative **disposable research lab**, not a production patch. It includes all candidates from v0.1–0.5 and new block VI: actual reduced physical runtime, pinned one-shot Windows launcher, persistent adaptive agent queue, corpus, grouped TRAIN fit, independent rescore, W-only causal ledger bridge and protected kernel probes. No new model has been run by the architect; Linux resource contract did not permit one. Windows compatibility, real tokenizer assets and new event-clock/ledger runtime must be validated on the user's machine. Do not copy reference sources into production.

## Start on Windows (PowerShell)

Extract to a **new** directory `reports/speech/ZIWAGO-INNOVATION-V1_lab` under Ziwago18 (the inner bundle directory is the lab root). Keep all files in it. Set paths:

```powershell
$root = 'C:\Users\yarma\Desktop\Ziwago18'
$lab = "$root\reports\speech\ZIWAGO-INNOVATION-V1_lab"
$py = "$root\reports\speech\.venvs\speech013r_py314\Scripts\python.exe"
& $py -I -B "$lab\lab\session_vi.py" --root $root --init
& $py -I -B "$lab\lab\preflight_vi.py"
& $py -I -B "$lab\lab\session_vi.py" --root $root --core
& $py -I -B "$lab\lab\session_vi.py" --root $root --recommend
```

If init exists, resume, do NOT reinitialize. If preflight fails, stop real launches and diagnose. Core wave is just the start; continue actively per NIGHT_RUNBOOK.md. Read AGENTS.md as binding task instructions. All CLI use `-I -B`; explicit sibling paths fixed. The original source and limiter pins must match. No external model, full checkpoint, production writes, package installs or earlier launchers. `reference/pinned` is a review snapshot, not an installed project.

## Components

| Block | Code / purpose | Evidence boundary |
|---|---|---|
| I | ordered_context, event_clock, event_sketch, pool_first | archive geometry, actual new multi-event acquisition pending |
| II | local_plasticity, margin_guard, causal_credit, causal_edges | fixed features and exact math; no native live upstream learning |
| III | structured_memory | short composition archive gain, long common suffix weak; no proven language gain |
| IV | sparse_compute, direct_readout, dispatch_policy, profile_kernels, packed_frames | archive parity and NumPy microprofile; no full-organism timing/power |
| V | event_ledger, ledger_sll_adapter, replay_policy, ledger_audit | transactional W-only evidence; no live physical recovery or self-learning proof |
| VI | runtime_vi, session_vi, launch_vi, rescore_vi, fit_vi, compare_vi, adapt_vi, overlay_vi, build_morning_vi | new physical route implementation, offline checks only so far |

See BLOCK_I..VI_DESIGN.md and review/. Earlier data are development. The archived full evidence ZIPs are not duplicated in this compact bundle. `archive_vi_smoke.py` requires the original SPEECH-025 evidence; its result in `review/vi_archive_smoke.json` is an adapter check, not a new experiment. Synthetic graph placeholders are unused in the test. The first run exposed float32 weight-rounding overshoot; the ledger now backtracks candidate length BEFORE commit with a bounded loop. No duplicate observation updates or relaxed budgets. The ordinary preflight does not require the external archive.

The runtime has fixed dimensions and bounded registered scientific variants. The agent can develop additional offline algorithms, but must not bypass the protected contract to run unreviewed live code. Repair overlays preserve exact science identity; they are not new hypothesis slots. All candidates remain OFF in production.
