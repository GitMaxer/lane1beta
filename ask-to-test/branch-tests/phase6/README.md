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

## Priority 2: matched-host native BPE/VSA 16×1024, true raster parity, PV

Actual fresh Flat constructor, Coincidence SLL 44 real registered BPE IDs, originally described eight input prompts, automatic routing, stock weights, 1 warmup window excluded, continued state 2×8 measured four-physical-tick windows/device/arm, seed71. Same second disposable Colab T4 host CPU+CUDA, same PyTorch CUDA build, 2 CPU threads; same seeds freshly constructed independently before device transfer, not full exact shared-runtime anchor. Measure native `life.present`+SLL `predict`, synchronize, exclude reporting and extra profiler window. Each arm fresh isolated subprocess. Raw receipt `native_<arm>_<device>.*`; `native_compare_cuda.json` and `native_compare_cpu.json` compare all actual raster, Mesh final-source, route, score and feature arrays retained in disposable host (not just aggregates). The script sets flags on actual owner objects: dense disables CSR on all 48 discovered `GenesisSynapse`s; sparse sets Mesh projection and vectorized learning flag (no learning in this forward throughput run, so vectorized-learning advantage not claimed here). Telemetry toggled on at the constructor.

| Arm | T4 median ms / physical tick | eventful windows /16 | zero final zonal Mesh ticks /64 | single-zone bursts >50% /64 | GPU allocated peak MiB |
|---|---:|---:|---:|---:|---:|
| main stock | 99.146 | 16 | 31 | 18 | 1857.3 |
| candidate stock | 95.496 | 16 | 31 | 18 | 1857.3 |
| candidate dense | 94.836 | 16 | 31 | 18 | 1857.3 |
| candidate sparse+vectorize | 92.969 | 16 | 31 | 18 | 1857.3 |
| candidate sparse+vectorize, telemetry on | 102.318 | 16 | 31 | 18 | 1857.2 |
| candidate PV gain .1 | 91.287 | 16 | 31 | 18 | 1857.3 |
| candidate PV gain .5 | 92.364 | 16 | 36 | 18 | 1857.3 |

Same Colab CPU main/candidate 105.780 /105.052 ms/tick. Candidate stock vs main T4 ~3.7% lower median, dense vs candidate only ~0.7%, sparse vs candidate ~2.6%, sparse telemetry ~10% slower than sparse without telemetry. No statistical confidence from one seed/short sequential arms; no major throughput breakthrough or meaningful VRAM gain. Full native 44-candidate, B=1 untrained sensory windows, not vocab-wide generation/training. 44/64 measured frames passed both sparse density and sample gates; additional code prerequisites apply, not a counted branch invocation.

**Actual tensor equality:** CUDA main→candidate stock: all 1,048,576 raster bits and 65,536 final Mesh source IDs equal, 128/128 route IDs, 16/16 event flags and selected IDs equal; max absolute features 8.94e-8, score 2.98e-8. Candidate→dense and candidate→sparse: all raster, final source and routes equal; features max 2.98e-8, scores exact, no token/event changes. Telemetry on vs off: same raster/source/routes/decisions with features max 4.47e-8, score max 2.98e-8. Main→candidate CPU: raster/final source/routes/decisions identical, features max 1.34e-7, scores exact. FP32 tolerance `1e-6` satisfied in these arms. This is measured output parity, not all state/weight/long trajectory parity.

**PV is a different mechanism, not a parity optimization.** Seed71 gain .1 differs by 2276 raster cells, 1609 final source IDs; quiet/burst counts unchanged. Gain .5 differs by 37,448 raster bits, 23,684 final source IDs, 74/128 active route IDs; 5 additional silent ticks with no burst-count reduction. 16/16 window events/selected untrained IDs still match stock in both. Independent local CPU seed43: stock 19 bursts/30 silent; .1 18/37; .5 8/37. Here .5 reduced bursts but increased silence and reduced active firing 20.61%→14.11%. This independently illustrates safety tradeoff, not universal benefit; don't activate default. Separate local CPU seed43 receipts and numeric comparisons included, not a second CUDA seed.

Profiler on candidate stock (one extra four-tick window, excluded from speed): successful CPU+CUDA profiler recorded 16,257 `cudaLaunchKernel`, 2,819 `cudaMemcpyAsync`, 2,390 `cudaStreamSynchronize`, 535.6 ms summed self CPU and 177.6 ms summed self-device (operator/kernel aggregation can overlap, not wall-clock utilization). Indicates fine-grained launch/synchronization overhead. Profiling window includes compact native frame reporting and profiler overhead; no ratio interpreted as exact utilization. Prioritize batching/fusing repeated native small operations and reducing actual sync boundaries rather than inferring 40% native speedup from one CSR kernel.

## Priority 4: actual native frame → SLTT bridge on T4

`native_sltt_frame_probe.py` captured 32 genuine ordered frames from native 16×1024 (8 real-BPE original red/blue cue windows ×4). Every frame contains real `chemistry.global_state['ach']` and `prediction_error_by_zone`, stored exact ticks and digest. Actual `fit_sltt_from_native_frames(... lr=.05)` receives predetermined target columns per window; result `status=NOT_ACCEPTED`, `provenance=exact_native_zone_event_frames`, row simplex max abs 1.19e-7 (passes atol1e-5), finite losses, 1855.4 MiB peak GPU, 45.73 ms/step. Native W/Mesh and captured frames SHA unchanged. **Aggregate loss gate fails on this fixture:** sequential fit first/last 1.09861→0.50776, but fixed-sequence replay mean 1.21066 before→1.47569 after. First-vs-last is confounded by different inputs/targets; not an overall loss decrease. Actual bridge plumbing executes within VRAM, not candidate acceptance or G3. `native_sltt_bridge_cuda.json` contains each pre/post replay loss, native ACh/PE/tick metadata, real target IDs and candidate metrics.

## Updated CI-green pin reconciled

[Issue comment 8130453024](https://github.com/GitMaxer/lane1beta/issues/22#issuecomment-8130453024) supplies new pin `d294eca2f60f34e892a738390b01f4b366595cc5` after our original requests were launched. Exact git diff from d4305c9: **one file only**, `tests/test_phase6_burst_sync_and_dr_ports.py`, 8 additions/2 deletions, correct `chem2.tick_id=2` used for integration/frame. `green-pin-test-only.diff` is verbatim. Independent exact seven-module CPU suite at green pin: **54 passed**, 1 warning, 7.82 s. Static audit core/harness/full runtime source hashes all identical to d4305c9, exact git diff has no runtime code modifications. Thus original exact d4305c9 T4 harness/native performance/bridge evidence applies to identical green-pin runtime implementation; the corrected test itself was re-run on CPU, not independently re-run in a new GPU runtime. Do not claim original GPU pytest had zero failures. CI aggregate 3,979 passes is the maintainer's report, not this independent executed suite count.

## Priority 3: true native online learning, A→B and protected retention

`native_phase6_learning.py` uses real `train_wave_with_neuromodulator_reward` (`spiking` + `hippocampus`) on public original synthetic lexical questions, genuine native BPE ids, 5 candidate outputs (red/blue/green/yellow/EOS). Stock physiology and native learned query preparation. No external decoder, no target passed into free evaluation. Each read-only free rollout starts from exact owner-restored state (digest checks around stages). Before fitting, first panel A is red/blue objects, B green/yellow; heldout paraphrase disjoint from teaching prompts. A training then distinct B; retention counts denominator only exact A content+learned EOS previously observed after A. One wave per family, actual native physical and learning receipts (not overall `tokens_trained` alone). CPU mini panel 2 pairs per family, 2 heldout each, 8 prompts across A/B; pre all 8, after A four A probes, after B all 8. GPU full panel 4 pairs per family, 4 heldout each, 16 prompts, pre/after A/after B each all 16. These two panel sizes are **not** pooled or cross-compared as if identical.

Opt-in bundle explicitly applies `logit_scale=8`, adaptive scale, zone-addressed router credit, RMSprop encoder, exponentiated Mesh, coincidence_top2, gated_blend, retention banks [.35,.65,.85,.96], Hill NO field, smooth-pressure taper .1. Native awake structural-pruning callers receive `min_fan_in>=1` only via a scoped diagnostic wrapper (no pruning forced); report actual calls. Observer computes number of before-positive rows that would reach zero under additive update at exact native update boundary, only counts actual row rejects for the row-reject policy; counterfactual for exponentiated is not an actual saved-row or pruned-edge count. Flags never activated in main. EOS classifier is native `tools/probes/eos_diagnostics.py` when available (main lacks it; raw native finish/committed IDs independently available). Train modules, exact prompts/receipts, EOS classification and resource guards in raw files.

### T4 full panel: partial result, bounded wall-time limit

All three arms (main, candidate stock, bundle) reached genuine pre-eval and A native training, then stopped at the per-process **240 s wall guard** during after-A evaluation. No device/generator crash, no memory guard, no B training or retention result on T4; do not infer those missing metrics. Peak process RSS 2,988 / 2,969 / 2,988 MiB. Both main and candidate stock pre free outcomes and train-A receipts identical (main lacks EOS diagnostic function, so raw bare output fields compare). Initial W/Mesh hashes identical across main/candidate, candidate stock/bundle same initial runtime digest before flags.

| Actual first A wave (T4, 4 pairs) | main stock | candidate stock | opt-in bundle |
|---|---:|---:|---:|
| Actual physical ticks | 16 | 16 | 16 |
| Valid native content/EOS updates /8 | 6 | 6 | 6 |
| Eventless SLL positions /8 | 2 | 2 | 2 |
| Awake f_mod=0 /16 samples | 0 | 0 | 0 |
| Captured language frames with >50% any zone spike /8 | 6 | 6 | 6 |
| Mean fresh zonal Mesh winner fraction | .6431 | .6431 | .7317 |
| Last 4 captured language ticks fresh winner fraction | .8308 | .8308 | .9902 |
| Actual row rejects | 0 | 0 | 0 (different rule) |
| Counterfactual additive would-prune rows | 0 | 0 | 10,079 |
| Actual structural / enforced minimum fan-in calls | 0/0 | 0/0 | 0/0 |

Higher fraction is not less silence or fewer bursts: same 2/8 captured language frames had no final zonal winner. Last-four ticks are actual training tail, not separately imposed silence; exact harness explicit quiet quarter analyzed separately. Native training status reports all four pairs `fully_trained` although 2/8 SLL positions eventless; behavioral claims must use actual event/credit receipts. GPU raw partial `full_learning_*.jsonl.gz`, guard/exit receipts `full_learning_*-receipt.json`. No accepted GPU retention gate. Both disposable free runtimes finally deleted, verified active count zero (`runtime-cleanup.json`). No additional allocation to bypass wall limits.

### Complete matched native 16×1024 reduced panel, CPU

To obtain an actual end-to-end A→B control rather than three interrupted GPU runs, local CPU three arms ran **same reduced panel** (seed 71, 2 teaching pairs per family and 2 heldout paraphrases per family, no heldout training). Main exact `1a055539`, candidate stock/bundle exact CI-green `d294eca` (runtime identical d4305c9). Same fresh initial W/Mesh hashes for all arms and exact initial runtime equality within candidate stock/bundle. All three exit 0, peak process RSS 2916.5/2917.1/2917.1 MiB; CPU PyTorch 2.14.1+cpu. Each stage's read-only full state restore verified. All 20 free probes/arm, genuine training A and B complete. No independent CUDA seed in learning due bounded runtime; independent CPU seed43 PV test above.

| CPU reduced paired full geometry | main stock | candidate stock | opt-in bundle |
|---|---:|---:|---:|
| A actual updates /4 positions | 2 | 2 | 2 |
| B actual updates /4 positions | 2 | 2 | 2 |
| Eventless positions A+B /8 | 4 | 4 | 4 |
| Awake f_mod=0 /16 samples | 0 | 0 | 0 |
| Captured language burst ticks /8 | 4 | 4 | 4 |
| Actual row rejects | 0 | 0 | 0 (different rule) |
| Counterfactual additive would-prune rows in B | 0 | 0 | 5,942 |
| A correct first decisions after A /4 | 2 | 2 | 2 |
| A exact content+learned EOS after A /4 | 0 | 0 | 0 |
| A exact protected retained / acquired after B | 0/0 (undefined) | 0/0 (undefined) | 0/0 (undefined) |
| A first correct after B /4 | 0 | 0 | 0 |
| B first correct after B /4 | 0 | 0 | 2 |
| B exact content+learned EOS after B /4 | 0 | 0 | 0 |

Stock main/candidate training receipts identical and behavioral outputs agree (except EOS diagnostic tool metadata), supporting default-path invariance for this small check. Bundle produced 2/4 B first correct vs 0/4 stock, but no exact response/EOS acquired in any arm. No protected A skill existed at after-A denominator; this is **not zero percent retention** but undefined retention gate. A/B training events remain equally sparse, actual zero-fmod never arose in this low-pressure panel, and no structural pruning caller executed (`min_fan_in` not exercised natively, independent unit test checks it). Bundle's mean fresh final zonal winner count fraction rises A .4556→.4734, B .3784→.4839; same silent/burst counts, not a causal demonstration of longer useful response. After B bundle emitted `token_budget` in 7/8 free responses and `no_mesh_event` in 1/8; stock premature learned EOS in 7/8 and no Mesh event in 1/8. Distinct termination failure mode; not progress on exact free speech. No gain in protected retention or exact heldout EOS justified.

Data: `cpu_full_mini_*.jsonl.gz` complete raw receipts (original literal free texts, training/physics counts, EOS diagnostics), `cpu-full-mini-learning-comparison.json` aggregate and flags. No private corpus/master checkpoint, no merger, no opt-in activation recommendation. Next useful work: improve eval throughput/efficient exact rollback before GPU paired A→B; obtain genuinely learned panel A with independent heldout correct+EOS, then test retention; do not scale mass training on an undefined retention gate. Use measured few-percent throughput differences as candidates, not promises. PR #19 green test fix is verified; runtime default behavior preserved on measured workloads.
