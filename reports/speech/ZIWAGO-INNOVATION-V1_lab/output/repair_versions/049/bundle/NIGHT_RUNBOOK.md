# Night runbook: 10h active research, not a fixed job list

Use AGENTS.md as safety contract. All times approximate priorities, not mandatory waits. Record actual elapsed time in output/RESEARCH_LOG.md. Agent remains responsible for decision loop; controller does not autonomously invent hypotheses. Use original deadline on resume.

## 0. Bootstrap and core (approx 0–2h)
Read README commands. `--init` first locks deadline and BPE corpus; preflight verifies manifest and 71 tests. Run `--core` once; it runs 10 train captures (five query/clock pairs ×2 seeds) then four dev generation jobs if train support permits. If core completes in minutes, immediately continue. If resource code3, inspect existing work offline; revisit only with material headroom. If technical failure, diagnose raw evidence, no automatic retry. No need to rerun past experiments. `--status` and `--recommend` report queue and remaining budget. Inspect actual strings, not just PASS. Compare event count histogram, no-event, total ticks, matched query/projection, grouped-CV, first/verb metrics. Prefer meaningful new experiment over repeated gates.

## 1. Adaptive live research (remaining budget; prioritize in this order)
Use new `--submit` JSON specs. Scientific slots are not rigidly partitioned; reserve about 8–12 for new-seed replication and final blind if useful signal, about 4–8 for W/ledger and profiles if justified. Do not run every suggested branch. 48 primary cap. Work on one cause at a time and keep matched controls.

1. If event quota2 genuinely gathers more real events than first, compare same spans count vs latency/dual/phase/hybrid, fixed17 control. Quantify event yield per tick, NLL/first/content on train-CV, eventless and useful free strings on dev. Quota4 only if there is evidence more time may add information. If fixed17 produces no extra real events, analyze refractory, dendrite drive, phase/ATP and upstream FF; develop a minimally justified offline candidate rather than turn up excitability. Do not change physiology.
2. Order task: match `lexical_only` vs `ordered_only` and/or `lexical_ordered`, two seeds, same clock/profile/corpus. Exact same-bag control; compare input distances, FF, raster and readout. Order binding is NOT a learned semantic parser. If order helps, evaluate new family dev free-run. If not, inspect where difference collapses and use actual stored trajectories to design a better positional binding or event accumulation candidate offline. Consider residual mix only when supported by data.
3. Structured memory: derive optional `memory_reset`, `memory_continuous`, `memory_only`, `zone_trace`, `zone_sum_matched`, `zone_change` from TRAIN capture without new model. Compare matched-width and matched timescale, shared vs separate, count vs memory, fresh gate and cross-token interference. Only promising train-selected candidate receives a live free-run spec. If optional graph reconstruction fails, archive exact error, use remaining modes, don't delete original trace. Compare with simple count. New seed or 2×64 only for clear information-capacity question; S024 did not establish width benefit.
4. Free generation: compare same full vocab and seed, frozen readout, actual prefixes. Collect real text, exact/first/verb/EOS, no event and first wrong target margin/rank. For teacher diagnostics use dev capture matched spec, use `compare_vi` common-head or own-head score. Dev can guide further decisions but is not blind. Do not use teacher forced as surrogate for useful free generation. Expanded vocabulary corpus is a transfer stress test, not open dialogue; test only if useful short sequences or a specific content bottleneck motivates it.
5. W learning: if physical signal supports the task, fit anchor family0 on a locked mode/λ. `adapt_vi` on TRAIN only compares native/contrast/diag/lowrank/within × guard/no guard. Match attempted update budget and report actual accepted path. If meaningful, run ledger job(s) on same capture configuration, one guard and one no-guard; then baseline and promoted learned W free-run on dev. Do not train on generated guesses. No `SLL.learn` or Mesh.learn. Investigate stale/tie/rounding failures; no duplicate observations. If anchor class support missing, do not invent labels or fit on other families. Keep ledger development useful even when language remains weak (e.g. observed stream, recovery design), not proof of self-learning.
6. Independent optimization: register `profile`, `credit` once each when admitted. Analyze actual source/eligibility/logit parity and speed. Only propose deployment if actual paired kernel evidence supports it; full route latency still pending. If resource block persists, improve sparse math, profile scheduling, bounded storage, test corner cases offline. Do not claim energy improvement without measurement.
7. Final confirmation: before inspecting any blind output, select candidate/controls using only train+dev, freeze exact specs incl head hash, `--lock-blind` list. Run locked comparison on new seed 20263902..05 and/or paired known seed using fresh train captures. Never select based on blind or reopen lock. If no useful candidate, report no blind claim; spend remaining time on root-cause analysis and implementable fixes. End with concrete next experiment, not generic status.

## Commands and spec examples
All commands with `$py`, `$root`, `$lab` from README. Use absolute JSON paths. `--submit` registers one spec and launches; `--preflight` dry only; `--register` does not launch. JSON `reason` required. Do not specify `slot` yourself. Existing identical science maps to existing slot; consumed never retried. All paths in job head field are relative to output/ (must be under fits). A capture spec:

```json
{"kind":"capture","seed":20263900,"profile":"native_tree_center","corpus":"order","query":"ordered_only","clock":"two","split":"train","modes":["dwell","span","history","raster","count","clock_only","first_latency","dual_clock","phase_mass","mesh_count","mesh_latency","mesh_phase"],"reason":"same-bag position binding, matched lexical control"}
```

Clocks `first,two,four,fixed17`; query `native,lexical_residual,lexical_only,ordered_only,ordered_residual,lexical_ordered,lexical_ordered_residual`; profiles `native_tree_center,native_tree_center_wide`; seeds 20263900..05. Corpus `simple,order,expanded`. Capture split `train,dev,blind`. Generate `dev,blind`. Ledger `train` only. `profile`/`credit` just kind+reason. No manual target or arbitrary scientific parameters. New offline code allowed under output/IMPLEMENTATION, not arbitrary protected child.

```powershell
& $py -I -B "$lab\lab\session_vi.py" --root $root --submit "$lab\output\my_job.json"
& $py -I -B "$lab\lab\fit_vi.py" "$lab\output\jobs\001" "$lab\output\fits\my_head.json" --derive-memory
# Optional fixed common mode and lambda selected on train:
& $py -I -B "$lab\lab\fit_vi.py" "$lab\output\jobs\001" "$lab\output\fits\my_span.json" --mode span --lam 0.1
& $py -I -B "$lab\lab\compare_vi.py" --capture "$lab\output\jobs\001" --pair "$lab\output\jobs\002" --out "$lab\output\pair.json"
& $py -I -B "$lab\lab\adapt_vi.py" "$lab\output\jobs\001" --mode span --lam 0.1 --out "$lab\output\adapt.json"
```

Slot numbers illustrative; use actual matching completed TRAIN capture, not a different seed or split. `--derive-memory` optional; if proposal provenance insufficient, choose SpikeMemory variants separately with `--mode`. Generate spec must match head configuration exactly:

```json
{"kind":"generate","seed":20263900,"profile":"native_tree_center","corpus":"order","query":"ordered_only","clock":"two","split":"dev","head":"fits/my_head.json","head_sha":"<actual SHA-256 from Get-FileHash>","reason":"free-run candidate selected on TRAIN"}
```

For ledger, fit same job `--scope family0 --mode span --lam 0.1` (predeclared mode/λ), then ledger spec with `kind: ledger`, `split: train`, anchor head and actual SHA, `metric: native|contrast|diag|lowrank|within`, `guard: true|false`, `budget: 0.005|0.02`. Ledger consumes only the other two training families. Promote after independent PASS: `fit_vi.py <actual ledger job> <new output/fits/head.json> --promote`. Baseline/learned generation specs differ only head. Compare initial head too, not full train-fit head as retention baseline. For `--lock-blind`, supply JSON array of final specs, before any blind job. Blind labels are not available as selection evidence.

## Repair protocol
Dry failure without reservation: no model consumed, fix environment/path problem without altering pinned source or scientific spec. Code bug after consumed model: preserve marker/raw/logs. If rescore fails due solely to offline analysis defect, repair/audit offline with original raw and explicit diff, not replay physics; never overwrite original audit. If actual model must be rerun and only a technical fix is needed: register same science spec plus `repair_of` old primary slot and new reason (`--register`). `overlay_vi.py --session <output/session.json> --slot 49` creates a copy. Fix only concrete allowed non-safety Python modules there. `overlay_vi.py ... --seal --reason "..."` seals changed manifest; run that overlay's `lab/launch_vi.py --root $root --session <base session> --spec <base specs/049.json>`. Original consumed slot remains consumed; overlay science identity unchanged. No fixing limiter, production pins, session clock, corpus or fit policy; no repairs for negative science, no second repair chain. If overlay not possible, work offline, do not bypass protections. Do not erase a stale active lock blindly; inspect process tree and archive problem.

## 9h15–10h: handoff (start earlier if archive large)
No new model jobs after work deadline. Write output/MORNING_DECISION.md with actual elapsed time, every completed/partial/blocked and unattempted job, physical metrics, real strings, paired outcomes, measured kernel timing, ledger decisions, exact candidate source/diff, production map, next decisive experiment. Record stop reason. Provide research log, output/IMPLEMENTATION (new code/offline evidence), blind lock, sources, resource logs. Check disk free well before finalization; do not delete traces. Run:

```powershell
& $py -I -B "$lab\lab\build_morning_vi.py" --root $root --session "$lab\output\session.json" --out "$root\reports\speech\ZIWAGO_INNOVATION_V1_evidence.zip"
```

If archive cannot be completed, preserve all raw output and explain exact blocker. Do not report unrun jobs as negative or PASS. No forced waiting to fill hours; meaningful active work until deadline or demonstrated legitimate stop condition. No model budget extension without new authorization.
