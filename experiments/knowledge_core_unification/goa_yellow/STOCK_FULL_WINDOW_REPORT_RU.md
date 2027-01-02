# GOA-YELLOW – full-window stock receipt coverage vs legacy computation

`test_stock_full_window_optional.py` – actual stock CPU experiment, no GOA firing/HKB source authority, no modifications to native/Blue/ASAP/plasticity/geometry. Existing fresh tiny Flat actual fixture, seed20261206, torch2.14.1+cpu, synthetic vocab/weights only. Two same predeclared actual acquired sources (2/2; 68 training ticks, real Event tick22 zone0 and tick68 zone1), no retries or constructed Events. Last opt-in test passed 1/1 in 44.369s.

## Joint parent and fixed matrix

Two documented stock flag values `IntegrationConfig.language_full_window=False/True` on disposable local fixture. Exactly restored original runtime parent (`export_runtime_state`/`load_runtime_state`, full core+cortex+SLL+RNG, bank/weights pin). Expected `True` parent is a data copy differing from original at **only** `core.life.attributes.cfg.attributes.language_full_window` Boolean; actual exported parent checked against that exact expected digest. Raw parent hashes for flag variants are different by declaration, not hidden/masked. Every arm starts at exact corresponding parent; restore original parent checked afterward. Fixed public recovery options 0/2/5 extra windows, two literal queries, matched CB/other CB/zero observe, max_tokens3, budget2, max_gain=.1, actual same acquired leases. 18 arms per flag = 36 total, no source reassignment, dose scaling or tuning after results.

## Actual result: receipt coverage succeeds, physical equality fails

| Aggregate over 18 arms | Legacy False | Full True |
|---|---:|---:|
| Actual elapsed/read ticks | 420 | 420 |
| Actual physical role window ticks/delivery rows | 384 | 384 |
| Stock receipt frame rows | 168 | **384** |
| Stock actual local Event objects | 168 | **384** |
| Missing Event rows | 216 | **0** |
| Positive native dose rows | 256 | 256 |
| Actual source-local eventful slots | 21 | 21 |
| Score rows / eventful | 42/30 | 42/30 |
| Generated fixture tokens | 30 | 30 |
| Natural EOS | 0 | 0 |

**908 actual stock ticks** (68 acquisition +420 legacy +420 full). Full coverage improves 43.75%→100%; **18/18 full-window arms** cover all actual observed delivery slots and local Event rows. Individual elapsed ticks 6/26/38 and role rows4/24/36 by cap, equal between flags. But actual per-tick physical/chemistry trajectory, delivered afferents/dose, stock score and selected output equal **only 6/18** pairs, precisely all cap0. **12/12 longer arms** diverge after common exact first **10 actual physical ticks / 8 delivered rows** (both queries and all 3 controls). Example cap2 CB zone0 sum actual dose `.182259→.183369`, zone1 `.182194→.183302`; cap5 zone0 `.271615→.272677`, zone1 `.271530→.272595`. Zero observe dose remains zero, yet actual trajectories/scores/selected output also diverge in all longer zero controls. Same output count is not same token sequence. No wrong-source causal/dose qualification: actual source zones remain distinct.

Stock reason from `Flat._present_language_window` (`flat.py` unchanged blob `947a807c9b37cfa88b89627b2d444132a089575d`): legacy returns only final recovery output's `zone_event_frames`, although deliveries accumulated through every recovery. With flag True, stock accumulates prior windows, concatenates `zone_event_frames` and spike-count windows, merges active expert union and computes temporal means (`combined_spikes`, `combined_l5_drive`, formal L5 and gating weights). The score/readout now sees earlier actual frames/aggregated values and can change next token inputs and chemistry. Thus flag is a **different supported physical/decoder computation**, not a transparent logging fix. Full-window qualification cannot retroactively repair legacy receipt gaps or establish same-trajectory semantic benefit. Actual score width17 fixture, no production vocabulary/semantic proof/learned utility or production HKB source association inferred.

## Read-only complete-window receipt contract for integrator (proposal, not activated)

Do **not** flip `language_full_window` only to make a verifier pass. Instead expose a separate observer-owned, bounded, complete **physical receipt** alongside existing legacy stock readout. Leave `Window.finish`, decoder outputs, stock role scheduler, stock Event values and user-selected flag untouched.

1. External local owner records `WindowStart(owner/clock incarnation, current bank revision, lease lineage/context epoch, source fingerprint, position, begin_tick, activation exact seal)` from actual stock role window; not from detached Graph or label. Authority must be live/native and separate from GOA. No HKB relation asserted. Observer owns a monotonic cut and actual local frame access. No cross-owner archive or raw `Event.key` as authority.
2. For every **actual** `life.tick`/existing local output frame while that Window is active, record immutable `ObservedTick(tick, active_zones, exact source-qualified afferent/geometry receipt, frame spike/Mesh final-source/chemistry hashes, local counts from actual typed frame, ATP/ADO energy at tick, observed source metadata)`. Obtain data directly from actual `ZoneEventFrame`, before any aggregation loses earlier frames. Per-zone raw arrays can remain in-process; publish compact hashes/counts only. Authenticate current frame issuer + clock + window/stock scope. A typed frame value or digest alone does not prove occurrence. Hard bounded by declared existing stock maximum continuation budget, reject overflow/gap/duplicate/wrong clock/foreign zone.
3. Independently retain stock `Window.deliveries` and stock `Event` objects (whatever stock actually emitted), not recreate absent ones. `WindowEnd(end_tick, receipt_tick_count, stock Event receipt keys, actual observed frame count, exact role/activation/lease verification)` must satisfy actual contiguous range `begin+1..end`, exactly one actual frame per tick. Verify every delivery against actual corresponding frame active zone, stock selected role/record/tile/source/geometry, exact stock role schedule modulo actual absolute tick and position, one slot per active zone/tick, actual dose cap formula and zero-dose base identity. Independently compare every available stock Event to real observed local counts/chemistry/source/record. Unmatched observed frame counts **remain raw observed frame evidence**, not reconstructed `Event`. Report `actual_ticks`, `stock_reported_ticks`, `actual_delivery_rows`, `actual_observer_rows`, `stock_event_rows`, `missing_stock_event_rows`, `source_local_eventful_observed_rows`, `source_local_eventful_stock_Event_rows`, and unfinished/deferred reasons independently.
4. Return only diagnostic/admission status, `execution_permitted=False`; require caller's exact current owner+bank+lease/source association separately. Incomplete/foreign/stale/tampered event/source/clock or delivery dose refuses qualified complete receipt; zero-dose row is observable not positive physical delivery. If stock Event coverage is partial but raw observer complete, emit explicit `raw_frame_coverage_complete / stock_Event_coverage_partial`; never fill missing Event identities or label complete physical proof. Under legacy example, raw 384 vs stock Event168 means 216 missing even though all raw frames observed. Full flag coverage384/384 belongs to a different realized physical trajectory.
5. Qualification: exact common parent A stock without observer vs B stock with read-only observer, same flag and all inputs/seed/budget; require identical actual physical tick/frame/dose/score/output and all relevant weights/current clock, with full-state digest caveats explicitly separate. Test actual recovery0/2/5, zero-dose observe, absent/deferred lanes, overbudget/gaps, duplicate/reordered rows, cross-source/owner, stale revision, zero/NaN doses and partial stock Event coverage. If observer affects native computation or clocks, do not admit. HKB→Page/Event source association still absent and cannot arise from this contract alone.

Proposal preserves the already observed negative; it does not edit native/default code, change physical duration, or solve semantic receiver efficacy. Optional stock fixture test requires only CPU deps and existing source fixture; no HKB core required because test is stock-only.

```bash
GOA_RUN_STOCK_NATIVE=1 GOA_STOCK_TEST_DIR=tests \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
python -m unittest experiments.knowledge_core_unification.goa_yellow.test_stock_full_window_optional -v
```
