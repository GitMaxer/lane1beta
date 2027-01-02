# GOA-YELLOW – complete legacy physical-window sidecar and non-interference

`physical_window_sidecar.py`: read-only observer/verification contract, no installed production hook, no native/Blue/runtime edits, no HKB/source identity creation. Requires actual stock `Session`, actual `CoordinateView/Lease`, exact in-process owner/chemistry/cortex/bank/session references, current source/revision, externally provided `PhysicalSessionCut` with clock incarnation, epoch and start clock, mandatory independently supplied `qualify_cut` and actual output-frame object `authenticate_frame` callbacks. In this experiment those authority handles are explicitly fixture only (actual stock tick/Frame/Event/Page objects are genuine). No execution or production association permission.

Each one-use tick token binds actual before-clock/window/delivery offset. After observed actual stock tick, verify exact same current owner/scope and before→after increment, actual frame type and clock/topology, per-zone separate ATP/ADO/load and own source spikes/Mesh tag counts, exact typed frame/chemistry digests, actual role/time/source/geometry, dose cap and zero-dose base invariants. All raw observer rows stay compact; no raw tensor/weights exported. Current active route zones must produce one unique actual delivery slot per tick; observer records actual `Window.delivered` rows as appended, compares exact original stock delivery list again at seal. Ordered windows pinned to stock actual role object and plan; gaps/replay/noncanonical phase/sham/foreign source or incomplete plan refuse. Hard cap on actual ticks, any observer error burns token/observer. At seal actual legacy `Session.windows` frame subset compared with full observed frames and complete stock delivered rows; only actual emitted `Session.events` objects checked against actual observed local counts/chem/source/record and positive-dose/observe semantics. **Missing stock Events remain missing**; `raw_coverage_complete` separate from `stock_event_coverage_complete`; even complete stock Event coverage does not grant production association. No future scheduling or source synthesis.

## Exact common-parent A/B (legacy False)

`test_stock_physical_sidecar_optional.py`, optional CPU stock actual tiny fixture (torch2.14.1+cpu, seed20261206, no GPT2/weights/checkpoints, arbitrary synthetic small input IDs). Same 2 predeclared actual Page/Event acquisitions (68 ticks, 8 token updates, actual Event tick22 zone0 and tick68 zone1, distinct code/owner-local sources), no retries/event fabrication. 18 fixed existing stock arms per condition: two literal queries × recovery cap0/2/5 × matched CB/other CB/zero observe. Same actual stock `life.tick` observer wrapper for comparing frame/chem outputs, only B additionally calls sidecar; actual stock argument/results unchanged. Exact full in-memory `export_runtime_state` parent restored before/after each arm, source/bank/weights/clock/RNG pins exact. 1/1 test passed, last run 34.457s.

| Actual aggregate per condition | A stock baseline | B stock + sidecar |
|---|---:|---:|
| Actual physical read ticks/frames | 420 | 420 |
| Actual observed role ticks/delivery rows | 384 | **384** |
| Positive native dose rows | 256 | 256 |
| Stock receipt frame rows | 168 | 168 |
| **Actual stock Event objects** | 168 | **168** |
| Missing stock Event rows | 216 | 216 |
| Raw actual local eventful delivered slots | 21 | 21 |
| Eventful actual native Event subset | 21 | 21 |
| Score rows/eventful, emitted tokens | 42/30, 30 | 42/30, 30 |

**18/18** A/B exact actual physical tick/frame/chemical/dose/role/activation/stock receipt/Event/score/full generation output (excluding only wall latency) and unchanged bank/exported trainable weights. Raw full post-state exact **17/18**; one differs exactly two allocation stamp `id/data_ptr` integers at documented stock apical memory_stamp path, all other post-state paths exact; raw mismatch retained, no normalized parent. 18/18 exact restored parent. **908 actual physical ticks** in paired matrix (68 acquisition +420 A +420 B); no extra tick from sidecar. All 18 B arms raw coverage complete, only 6/18 short cap arms complete native Event coverage. **384/384 raw actual deliveries ≠ 384 stock Events**. 168 native Event objects exactly original emitted subset, 216 missing (56.25%), no new Event constructed. All B audits `production_association_permitted=False`.

Additional actual negative controls: **15 zero-tick refusals** (foreign owner/bank/source/revision/context/clock/start, missing cut authority/frame authenticator, fixture live, overbudget, replay/overlap/closed ticket); parent unchanged. Separate extra **6-tick actual stock read** then duplicate an already emitted stock Event object in ephemeral receipt fixture: seal refuses replay, exact parent restored. Distinct from paired 384-row denominator (914 total incl extra rejected read). This proves the observer can retain complete *raw* coverage without changing legacy physical trajectory, not that legacy stock produced missing Events, not production HKB↔Page/Event link or semantic efficacy. Full-window flag previous report remains different computation; sidecar does not flip it.

## Reproduction

Optional stock CPU fixture; default detached CI explicit skip. No HKB core or model assets required. After copying files to GOA package:

```bash
GOA_RUN_STOCK_NATIVE=1 GOA_STOCK_TEST_DIR=tests \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
python -m unittest experiments.knowledge_core_unification.goa_yellow.test_stock_physical_sidecar_optional -v
```
