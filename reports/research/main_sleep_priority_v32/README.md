# V32 — exactly one current SWR write per same native window

Started ~01:34 UTC. Receiver is same detached main pin V31. Distinct
experiment: choose ONE already current resident from the same
native-selected seeded window (not replacing native episode selection).
A real current-seeded preview executes actual SWR and writer, clone
restored byte exactly, then actual single-write matched-seeded execution.
This costs two direct native windows; preview writer work is not free,
not a recommendation for deployment. Need a genuinely read-only
native planning seam before any runtime promotion.

Compare two random current controls, actual callback TD weight,
existing native apical target margin deficit, and least prior
write-count then deficit. Margin observed from authentic resident
query/target payload, no heldout labels, no invented episode.
First attempted measurement revealed actual sparse logits mutate
runtime digest (cache/telemetry). Fixed by complete owner snapshot
and verified rollback around each margin measurement, *not*
weakening guard. 257/300 priority measurements touched runtime
digest and all restored. Both preview and single-write native windows
matched exactly across arms, current-only writer count exactly one.

5 fresh seeds 853/857/859/863/877; each arm 60 actual +60 preview
windows, 240+240 attempts, 204 discarded preview writes and 60
final actual writes. Total 600 direct SWR windows, 2400 episode
attempts, 1320 actual writer invocations including 1020 rolled back.
All 300 final writes current, zero stale or contested, zero
physical whole-organism ticks. 35/35 native historical/current
support retained, 5/5 contested route abstain per arm.

| arm | current apical top /35 | mean current margin | distinct current owners summed |
|---|---:|---:|---:|
| random0 |13|.06825|21|
| random1 |13|.06798|23|
| TD |7|.06768|18|
| deficit |20|.06817|30|
| balanced+deficit |20|.06817|30|

Both deficit and balanced choose same results here (no independent
balance gain); improved top count over both random controls with
identical observed windows, dose and preview cost. Mean margin
essentially same, diversity improved. TD alone underperforms.
No release: controlled apical top-1 only, no free language evidence
or physical NREM scheduling, costly preview. Next design a
nonmutating exact native selection receipt (or an explicitly
measured staged candidate) before trying full real sleep.
5 focused CPU tests (including actual preview/single-write and V19
rollback). Main source bytes unchanged.

```sh
# Start with V31 staged detached checkout.
cp tools/probes/main_requalification/sleep_priority_v32.py /tmp/lane-main-v31/tools/probes/deep_research/sleep_priority_v32.py
cp tools/probes/main_requalification/sleep_priority_tests.py /tmp/lane-main-v31/tests/test_main_sleep_priority_v32.py
cd /tmp/lane-main-v31
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_main_sleep_priority_v32.py tests/test_main_requalification_versioned_sleep.py
python -m tools.probes.deep_research.sleep_priority_v32 --output-dir /tmp/v32
git diff --exit-code HEAD -- ziwago
```
