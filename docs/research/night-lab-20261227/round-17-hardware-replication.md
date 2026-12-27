# Round 17 – independent CPU performance/readiness replication

Pinned combined research baseline `7e72626fd730b9c0cef1be363265b69b188d6f8e`. CPU PyTorch 2.6.0+cpu. Research-only instrumentation, no production edits, main/GPU/checkpoint/official trainer access or stage release. Measurement scopes are deliberately separate: isolated operation, actual tiny owner, complete staged integrity artifact hashing, reported physical warmup, caller wall. The shared nine-logical-CPU host was heavily contended (load ~7–9 during overlapping research work). Alternating arm order, raw repetitions and negative/noisy results retained; no claims from favorable individual timings.

## R11: winner eligibility candidate not ready for deployment

Independently ran the existing benchmark on exact current native source. AST equality confirms `_zonal_winner_eligibility` unchanged from R11 base `faa4ace382e2586f7304dc8d6f8a7d608ce16875`. A new regression checks historical reference, current actual helper and guarded `torch.take` candidate all have the same raw digest. Current helper still unconditionally runs during `CorticalSynapticMesh.integrate` despite telemetry/capture flag off; thus whole-owner timing actually exercises the relevant operation.

Actual owner: zones16×population1024×fanout4, singleton batch, two active routes, same fixed event stream (global spike fraction .006434). One CPU thread, 8 alternating reps×20 isolated kernel calls/12 actual integrate calls; five complete paired receipts and whole owner final raw SHA match historical R11 exactly: `101a853720277f59efb12bd2985262abee9e79322234247836f4cd3fe3472592`.

| Scope | R11 historical | R17 independent ms | ratio |
|---|---:|---:|---:|
| isolated winner eligibility | 1.142× | .7900 → .6717 | 1.176× |
| actual Mesh integrate | .998× | 1.6964 → 1.6438 | 1.032× |

The actual owner run contained an 8.7ms baseline repetition versus ordinary ~1.4–1.9ms. A second more heavily contended run gave isolated 3.175→4.868ms (**.652×**, reversal) and actual owner 6.269→4.437ms (1.413×), including repetitions up to52ms and again exact historical final owner SHA. The reverse directions under contention make these rates unsuitable as reliable speed estimates. The known isolated improvement in the first run does not justify dispatch deployment. Preserve current native implementation.

## R12: deterministic before-image saving replicated, scope not widened

Exact prior `_prepare_overlap_safe_sources` extracted with AST from `1c4a760c7f26fe6581be765cecfebda326ebfb00`, tested in same current restore path. Re-ran heavy-overlap existing benchmark (24 repeated aliases, two 1MiB FP32 sources) and independently instrumented actual native Flat restore with seven aliases:

| property | old | current |
|---|---:|---:|
| actual cloned source owners x/y | [1,8] | [1,1] |
| alias multiplicity | [1,8] | [1,8] |
| destination version deltas | [1,1] | [1,1] |
| complete raw restored SHA | same | same |

Exact raw SHA `1681d5d3065d22bd78a2af7228df7d202802f5c03623d6575e45b4eb3d350a48`, identical to historical R12. For 24 aliases, 26→2 source copies by construction; 24 MiB transient copy traffic eliminated per heavy-overlap preflight, **not** a retained peak memory claim.

| Scope | R12 historical | R17 independent ms | ratio |
|---|---:|---:|---:|
| isolated heavy-overlap preflight | 4.20× | 11.008 → 2.967 | 3.710× |
| native tiny heavy-overlap restore (no disk transaction) | 1.353× | 74.432 → 50.984 | 1.460× |
| ordinary tiny restore (no induced alias overlap) | not claimed | 109.366 → 118.734 | .921× |

Ordinary control's raw complete owner SHA `de14117fb01d04ccc7b7d0cd0403bff0f2fbe1be2d0aa87fcc61485d8de11b1f` restored on all 24 calls. Timings highly noisy (ordinary individual 25–362ms). The deterministic allocation count and exact state/alias retention support keeping R12 narrow fix; **no** ordinary snapshot or full-organism speedup claim. Actual measured restores exclude transactional disk backup and setup/hash outside timed window.

## R16: actual pin call count and bounded artifact-hash cost

Current exact `data_sha256` AST unchanged vs R16 original `0c79da9d3798c06abfe514c7b555b0cef2665e96`; only chunk materialization and caller integrity mechanisms changed. Extract pinned prior `_tensor_chunks` with AST and run it against the current complete artifact digest. All ordinary synthetic artifact-pair hashes match exactly under both implementations, including multi-chunk contiguous and strided arrays.

### Actual tiny native staged protocol

Use the real tiny Flat Wave39 eventful fixture (protocol scorer, **not** language-quality evaluation), one actual staged trial unwrapped and one instrumented on the same restored owner. Count, time and check direct current `_staged_artifact_pins` calls only. All happen outside active physical callback (instrumentation asserts this). Actual normalized report SHA excluding measured wall fields only: `2a128cb63a60fc72f5557bddeb1c4c163e3c97ea2956a8832d9547a2208be91e` in both. Original and restored full runtime SHA `705d597ee859e64eeaf3e5a052764383bcfae9c7386c59150d0e220f9cafcc10`.

| Actual tiny measurement | retained run |
|---|---:|
| full artifact-pair pin calls | 23 |
| native case probes / warmup callbacks | 12 / 2 |
| time in pin pairs | 14.90ms |
| total measured physical callback wall (probes / warmup) | 440.28ms / 61.55ms |
| reported physical warmup wall | 61.57ms |
| reported trial wall (starts after initial validation) | 1.632s |
| entire caller duration including preflight | 1.699s |
| unwrapped entire caller duration | 1.680s |

Pin pairs ~0.88% of this tiny caller wall. Independent repeat on the more contended host gives the exact same 23 calls, raw state SHA and normalized report SHA, pin wall88.97ms / overall caller11.504s (~0.77%), reported physical warmup1.005s, unwrapped caller10.770s. This is measured *one fixture*, not comparable to G3 or a universal percentage; total caller includes other repeated hashes, state snapshots, native source digest, and validation; pin timing measures only the explicit additive complete-pair hashes. No hash cost is falsely assigned to physical warmup. No learning or released slot tested.

### Scaled complete synthetic artifact pairs

Use real fixture metadata framing and independent synthetic FP32 source & candidate arrays, explicitly label formats `SYNTHETIC_HASH_COST_ONLY`. These are **not valid candidates** (no claims about tokenizer/slot manifest); never installed or verified on a larger organism. Full artifact pin pair `data_sha256(export), data_sha256(candidate)` time, not just tensor SHA. Ordinary raw digest equality verified all arms/calls. One CPU thread, alternating six reps×2; array creation and other admission validation excluded.

| Decoder shape/layout | tensor bytes per pair | old chunk median | current median | old/current |
|---|---:|---:|---:|---:|
| 516×2 contiguous | 8,256 B | 2.004ms | 1.016ms | 1.973× |
| 516×8,192 contiguous | 33,816,576 B | 23.221ms | 22.348ms | 1.039× |
| 516×50,257 contiguous | 207,460,896 B | 154.562ms | 197.809ms | .781× |
| 516×8,192 strided | 33,816,576 B | 117.486ms | 127.718ms | .920× |

Second run under higher contention, same pair digests and byte volume: 516×2 old/current .692/.311ms, 516×8,192 contiguous 187.15/253.59ms, 516×50,257 contiguous 759.50/794.00ms, 516×8,192 strided 127.32/94.06ms. Large contended raw pairs exhibit broad variation (e.g. first 516×50,257 old .125–.633s, current .138–.411s; second old .240–1.164s, current .305–1.339s); ratios change markedly. No robust slowdown/speedup attribution to new chunk branches. Exact byte equality is the primary digest result. With **same count only** 23 pairs ×207.46MB = 4.7716GB tensor byte reads and 23×.1978s = 4.550s arithmetic from first isolated median (second 23×.7940s = 18.262s under contention). This is a useful scale warning, not G3 stage time, GPU throughput, cost extrapolation for different case schedules, or justification to weaken the independent provenance gate. Payload and source artifacts may be far larger/smaller across slots; staged trial pin counts depend on case schedule, and complete stage includes additional independent validation/hashing/rollback.

Scientific priority: retain all exact artifact pins until genuine end-to-end measured overhead is shown material. If optimizing transport/metadata in future, prove immutability or exact equivalent rehash at each required boundary. Version counters or cached SHA alone are not adversarial-proof artifact identity; do not skip durable drift checks to save time. R16 lazy digest and staged provenance remain separately scoped; no lazy stage support claim.

## Reproduction and score

```bash
export PYTHONPATH=$PWD:$PWD/tests
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/nightlab-cpu/bin/python tools/probes/night11_mesh_take_bench.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /tmp/nightlab-cpu/bin/python tools/probes/night12_snapshot_clone_bench.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /tmp/nightlab-cpu/bin/python tools/probes/nightlab_round17_restore_replication.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/nightlab-cpu/bin/python tools/probes/nightlab_round17_hash_budget.py
```

E5 I3 C1 R0 = 15 (2E+2I−C−2R). Independent actual operation and full-owner exact parity; cost/coverage warning supports correct future investment, not runtime adoption. No production code, policy, trainer, checkpoints, main or GPU changes.

Final CPU gate: **99 passed** in 121.75s (one existing pytest-plugin deprecation warning), covering new independent budget regressions, R11 actual Mesh eligibility/projection, R12 overlap restore, R16 lazy digest and staged provenance.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD:$PWD/tests /tmp/nightlab-cpu/bin/python -m pytest -q tests/test_nightlab_17_budget_replication.py tests/test_night11_mesh_take.py tests/test_wave11_mesh_eligibility.py tests/test_wave38_perf_mesh_projection.py tests/test_night12_snapshot_overlap.py tests/test_nightlab_16_lazy_digest.py tests/test_nightlab_16_staged_provenance.py
```
