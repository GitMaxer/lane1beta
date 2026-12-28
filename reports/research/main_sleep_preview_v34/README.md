# V34 — exact read-only SWR selection preview on actual current main

Started ~01:38 UTC. V32's measured priority benefit required two
real direct SWR windows (preview writer then rollback plus accepted
one-write), expensive and not deployable. Current pinned native
_hypocampus_ has a pure preparation/window seam:
`_prepare_swr_replay(True)` -> validated priorities, epochs, batch;
`_swr_window(seed,k,n,"auto",errs)` -> exact contiguous direction.
Use a cloned independent CPU torch RNG with current owner RNG state,
identical current-mask normalized priorities from existing V31
policy, native torch.multinomial then existing native window function.
Produces read-only fingerprinted plan, exact chosen IDs and TD
weights; no native writer, replay, sleep or clock run at preview.
Re-derive plan before executing actual matched-seeded single write,
refuse owner/journal/model staleness and forged fingerprints.
Validate actual selected IDs, direction, callback TD, exact
post-draw native RNG, one current apical write and rollback
entire owner on mismatch. Pure planning is not a new native hook;
this is detached main diagnostic only, version-specific native
contract is pinned and overrides refused. No current resident or
closed chemistry gate refuses without RNG consumption.

## Matched V32 requalification (same seeds, not new independent discovery)
5 seeds 853/857/859/863/877; **300/300 chosen IDs, complete native
actual receipts and measured margins identical**, entire scores.csv
byte-identical to V32 (compared independent output files).
Exactly 300 actual direct SWR windows/1200 episode attempts/300
current writes, vs V32 600/2400/1320 incl discarded previews.
600 read-only plan evaluations including rederivation. Eliminates
300 actual preview windows and 1020 rolled-back writer invocations
in this explicit research harness. Not native wall-time acceleration,
no skipped physical organism tick (direct seam performs zero).

Deficit and balanced 20/35 top-1 vs 13/35 both random, TD7/35,
same actual scores/margins as V32, no new accuracy claim. Main
runtime diff empty, no change to default SWR. 3 focused tests
including altered/forged receipt rederived, closed chemistry gate,
stale owner refusal, exact RNG and actual selected identity.

## Fresh coverage of native REM-interleaved cohorts and reverse direction
6 new seeds: 3 ordinary fresh error .1 and 3 high error 2.5. Actually
run native REM age on sixteen initial resident episodes, then append
one fresh current revision via native V21 append. Each receiver
16 aged +1 fresh,12 actual direct SWR windows, 72 windows/288 attempts/
72 current writes total, cloned plans exact with native interleave
counter, 6 closed gate refusals with exact unchanged state. High-error
fresh panel includes **23 reverse /36**, ordinary 0/36, verifies
both native auto directions. 6 REM calls are direct controlled
hippocampal seams, not fabricated whole organism NREM/REM ticks.
No stale write, no private data, no G3.

Reproduce from V31 staged main:
```sh
# from research checkout
for f in sleep_preview_v34.py sleep_preview_panel_v34.py sleep_preview_interleave_v34.py; do
  cp tools/probes/main_requalification/$f /tmp/lane-main-v31/tools/probes/deep_research/$f
done
cp tools/probes/main_requalification/sleep_preview_tests.py /tmp/lane-main-v31/tests/test_main_sleep_preview_v34.py
cd /tmp/lane-main-v31
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_main_sleep_preview_v34.py tests/test_main_sleep_priority_v32.py
python -m tools.probes.deep_research.sleep_preview_panel_v34 --output-dir /tmp/v34
python -m tools.probes.deep_research.sleep_preview_interleave_v34 --output-dir /tmp/v34
python -m tools.probes.deep_research.sleep_preview_interleave_v34 --seeds 953 967 971 --high-error --output-dir /tmp/v34
git diff --exit-code HEAD -- ziwago
```
Strict conditions: exact pinned current main receiver; actual native
seed proof, complete owner and RNG checks; no automatic use on live
organism. Future V38 tests physical dwell/readout consequences only if
authorized disposable full-state owners and real phase transitions
are available. Preserve default native sleep path.
