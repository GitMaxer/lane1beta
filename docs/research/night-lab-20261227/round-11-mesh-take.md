# Round 11 — CPU singleton Mesh winner lookup: exact but no reproducible owner speedup

Exact baseline faa4ace382e2586f7304dc8d6f8a7d608ce16875. CPU Torch2.6.0. **Probe-only outcome; production path retained** because final owner benchmark did not demonstrate acceleration.

Existing winner eligibility performs general advanced indexing `final_source[:,targets]` then equality by zone and permutes to [zone,batch,population,edge]. For B=1 on CPU, the indexing can be expressed as a shaped `torch.take(final_source[0],targets)` into one physical source row. It preserves target order, duplicates, negative-index convention and the exact bool gate; original multiplications, contiguous layout and mean reduction remain. Candidate is guarded to B1 CPU with matching real tensor metadata; B>1/CUDA uses old general indexing. No singleton mean shortcut that could change signed-zero/NaN payload bytes.

Other candidates tested and rejected: generalized 2D index_select gather (B1/B4/B8 isolated medians 0.70×/0.66×/0.62× baseline), highly sparse active-row gather with finite-weights/indices and density scans (observed substantial regression in heavily loaded host, aborted further sweep). Do not combine without new profiling. `torch.take` isolated initial kernel benefit on one thread 3.00→2.06ms (1.46×), and initial preliminary actual owner 20.899→14.526ms (1.44×), but host load varied wildly (per-repetition 1.8–30ms actual owner). That result is not reliable as an acceleration claim.

## Final reproducible benchmark

The guarded candidate was tested with an actual native CorticalSynapticMesh, 16 zones ×1024 population, fanout4, B1, two active zones 0 and7, gate .6/.4, actual global spike fraction .006434; random fixed physical event samples. CPU 1 thread, eight alternating repetitions, 20 kernel calls per repetition / 12 native integrate calls per repetition. Native owner default telemetry off. Five initial paired physical ticks with complete raw output and owner state SHA, both equal. Final owner state identical after the timed trajectories too.

| Scope | Reference median ms | Candidate median ms | Ratio |
|---|---:|---:|---:|
| Winner eligibility only | 0.86445 | 0.75683 | 1.14220× |
| Full actual Mesh integrate | 1.93274 | 1.93659 | 0.99801× |

Final owner speed is essentially neutral, despite small isolated kernel saving. Full raw measurements and hashes are in adjacent JSON. Final owner SHA 101a853720277f59efb12bd2985262abee9e79322234247836f4cd3fe3472592. **No production dispatch adopted;** candidate stays in standalone benchmark for further controlled evaluation. No GPU or full organism performance inference.

## Exactness tests

New tests compare raw bytes on B1/B3, dense/sparse/silent, duplicate/negative target indices, strided storage, nonfinite values/payloads, signed zero. Actual 24 owner ticks (B1/B3), forced tied input/silence/duplicate-target cases, occasional real Mesh learning, verify complete receipts and complete owner state SHA, including weights and eligibility. Also explicitly verify candidate lookup dispatch only B1 CPU. Existing Wave11 eligibility and Wave38 projection suites included, **51 tests passed in 2.96 s (final probe-only checkout)**. No state modifications other than controlled local CPU test fixtures; production restored to exact baseline.

Commands:
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /tmp/nightlab-cpu/bin/python tools/probes/night11_mesh_take_bench.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/nightlab-cpu/bin/python -m pytest -q tests/test_night11_mesh_take.py tests/test_wave11_mesh_eligibility.py tests/test_wave38_perf_mesh_projection.py --tb=short
```

Priority of further adoption E5 I0 C2 R1 = **6** (2E+2I−C−2R). Strong exactness evidence, no replicated whole-owner gain. Retest on quiet CPU if worthwhile, do not claim speed-up from selecting favorable run. No GPU, checkpoints, main, push, external trainer, native policy or default-dispatch changes.
