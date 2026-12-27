# PR #19 Phase 1–6 independent request (issue #22)

Request [8130155865](https://github.com/GitMaxer/lane1beta/issues/22#issuecomment-8130155865), superseding Phase6 pin [8130238792](https://github.com/GitMaxer/lane1beta/issues/22#issuecomment-8130238792). Tested exact candidate `d4305c982996e4096a197464ba3b6b5c457e6ae5` against exact main `1a055539cb67f38c68f983d349c4dc9464847e33`; both disposable public checkouts. No production source/checkpoint changes, no merge/default activation. T4 Colab Free, source SHA verified. CPU local PyTorch 2.14.1+cpu, CUDA torch 2.14.1+cu130 per setup; all actual resource and output limitations recorded. This ledger is append-only as stages resolve.

## Priority 1: requested exact harness and test suite

```
python -m tools.probes.t4_phase12_ablation --device cuda --neurons 1024 --zones 16 --ticks 32
python -m pytest -q tests/test_phase1_lane1beta_improvements.py tests/test_phase1b_d2h_and_wave45.py tests/test_phase2_innovations.py tests/test_phase3_innovations.py tests/test_phase4_innovations.py tests/test_phase5_optimizations.py tests/test_phase6_burst_sync_and_dr_ports.py --disable-warnings
```

Exact CUDA harness returned exit 0, no CUDA device/generator crashes. CPU exact same harness with `--device cpu` exit 0. Both suites: **53 passed, 1 failed**. The requested CUDA pytest command was run in a CUDA-capable process (Phase1b explicitly runs CPU and CUDA paths), not all test modules automatically move to GPU; several tests explicitly set CPU. The failing Phase6 test creates `MeshChemicalSnapshot(tick_id=1)` and passes it into integration and frame for tick 2 (`tests/test_phase6_burst_sync_and_dr_ports.py:62/70`), triggering the expected invariant guard `ValueError: Mesh chemistry and zonal spikes must share a tick` (`moe_cortex.py:2150`). In a disposable in-memory source copy, replacing both usages on tick 2 with `dataclasses.replace(chem,tick_id=2)` makes the test pass (observed zonal_source_mask_count=5). This diagnoses a stale fixture, not a bypass of invariant or a claim that the unchanged suite passed. No source edits in tested checkout. Exact logs and diagnostic included. CPU harness/pytest on local CPU, not same Colab host.

| Exact harness isolated metric | CUDA T4 | local CPU |
|---|---:|---:|
| Mesh stock ms/tick | 13.1004 | 0.8729 |
| Mesh alternate bundled ms/tick | 5.7028 | see raw |
| Mesh sparse ms/tick | 3.3044 | see raw |
| Mesh vectorize False / True ms | 5.0349 / 2.3464 | 4.6132 / 15.6436 |
| Update norm False / True | 0.019369 / 0.019369 | 0.019368 / 0.019368 |
| CSR / dense ms/call | 0.0713 / 0.0436 | skipped by CPU harness |

Vectorize norms equal at reported six decimal places, meets `1e-6` at displayed precision (not raw tensor parity). Single sequential timing with warmup only where source provides it: cold first-arm overhead and order confound possible; neither isolated Mesh nor synapse benchmark is full native speedup. All three Mesh arms eventful fraction .75 and quiet-tail activity 1.0; no actual speech claim. Scale beta target NLL 6.0895 → .4578 → .0001 → -0.0 (aligned synthetic target); physiology hard threshold 196/300 awake zero-fmod vs smooth 0/300; volume peak-normalized 10s tail 1.0 vs Hill .000632; isolated stop-head after train p_continue .0734, p_stop .9474. All results and exact raw reports in `cuda-harness.json`, `cpu-harness.json`. The scalar physiology, volume and stop gates in this CUDA harness actually reside on CPU by design.

**Negative PV result:** stock T4 column fixture had 22/32 silent and 3 bursts >50%; gain 0.5, 1.5, 3.0 each had 32/32 silent, zero firing. Local CPU stock 23/32 silent, all gain arms 32/32 silent. Removing bursts by abolishing spikes is not a useful physiological improvement. Need real full native event/gate measurements before any activation.

First disposable runtime successfully ran exact harness and CUDA pytest and was deleted, active runtime count 0. Local orchestration wrapper encountered a NameError after completing those runs, before additional jobs; recorded as runner failure, not repository failure. Additional requested runs use a fresh free runtime only after verified cleanup, not a quota bypass.

## Optional static audit (priority 5)

Exact `python -m tools.probes.audit_monolith_and_syncs --top 12 --with-partition-sha` succeeded: 240 Python files, 78,628 lines, 786 regex D2H calls across scanned tree (not hot-loop dynamic count). `v1_spec` raw external imports =5, all from **v2_spec legacy code itself**; `v2_spec` external imports=0. Outside both legacy specification packages, zero references to v1/v2 in this static audit. SCCO external edges 7. No parse errors expected; see raw `static-audit.json`.

- core SHA-256 `83a2937e78066d5663bd18208b847ec804940a831fc592039ed8acef61c0bb40`
- harness SHA-256 `03aded18c6ed2423a5558f2643a3465616c5125b591889272d9c3050a2df3d2c`
- full runtime SHA-256 `59e2bd6c2d6adbb2afb4bba9469cce8e0f9f0a1d58a4dc9b8e5be60f9a333c35`

## Additional priorities in progress

End-to-end same-host real native 16×1024 flag ablations; native frame SLTT candidate; online learning/retention. No accepted G3/learning claim from component harness.
