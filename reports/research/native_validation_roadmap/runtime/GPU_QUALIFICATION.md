# Remaining runtime candidates — admission status at 4aa4290

No CUDA hardware/software on this isolated cloud worker (PyTorch 2.16.0+cpu,
`torch.version.cuda=None`, `torch.cuda.is_available()==False`, compiled
arch list empty). This is a *blocked device test*, not a negative GPU result.
Do not install packages, provision paid instances, start the user's laptop,
or run code on neuromorphic hardware in this experiment.

| Roadmap candidate | Existing project and evidence | Remaining independent experimental gate |
|---|---|---|
| SynOut discard and external-clock quiet-only | [Previous detached proof](https://github.com/GitMaxer/lane1beta/tree/1095ca5d4fca254783fab0309ab4f21eeff5407d/reports/research/native_synout_readback) showed 68→28/40 scalar operator events on 20 real column learn calls, 233 CPU tests and exact measured physical/read/owner parity; wall gains did not replicate. | Requalify exact current source; test quiet-only and discarded result separately with actual device on same native owned path, not all .item events. Explicit CUDA compatibility, before/after DtoH counts or synchronization causality and unprofiled p50/p95. Guard public direct SynOut/monkeypatch, AMP and delayed DA, caller-owned clock. |
| 2-AG pointwise fusion | `column.py::_apply_volume_ejection` has exact CPU inactive path; CUDA still `_volume_ejection_reference`. [Wave30](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/docs/archive/WAVE30_PHYSICAL_KERNEL_PERFORMANCE.md) isolated CPU inactive improved, not whole-column. | A detached pure device output kernel with scalar release predicate stays on device; inactive returns original raw bits, including signed zeros/NaN/out-of-range dormant resources; active separate native rounding/clamp; one unchanged outer `resource.copy_(result)`. Test NaN release, FP32/subnormal/overflow, versions, noncanonical fallback, actual state and clocks; only if actual profile identifies sizable cost. No unsafe raw pointer mutation or host branch. |
| SLL local rank-one writer | `spiking_language.py::_update_projector` already tiles 4MiB and reuses CUDA scratch; full vocabulary score avoids W-gather. | Measure predict, W@error, writer and raw/applied norm separately before fusing. Exact pre-W transpose, optimizer/decay/RMSProp, native rounded delta, norm reductions, version/ownership and finite guards, full 50,257 IDs and learned EOS. Compare actual tiled stock, detached nvrtc/custom path, and optional cuBLAS GER only as a numerical reference; not assumed bit exact. |
| B1 GPU ordered Mesh | [CPU reverse-index report](https://github.com/GitMaxer/lane1beta/tree/9c1c9d516a45177560fd0d73151986677da605be/reports/research/ordered_mesh_routing_20261228) reproduced 24 native ticks exactly but CPU guarded route was 12–14× slower. Existing sparse path is opt-in CPU B≥4. | Benchmark stock repeated atomic and deterministic Torch stock separately, then actual GPU stable-ordinal per-destination FP32 path on B=1 same device. Check distinct recurrent path, final source −1/−2, ties, actual nonzero/eligibility and owner/W/RNG. Explicit invalidation and no duplicate W; compare active-list scan/sort only if actual density, latency justify. |
| Scoped CUDA graphs | `column_accelerator` already has resident synapse lease guards; full Flat has host chemistry, clocks, branches, dynamic shapes, mutable owner/RNG and restore. | Only a pure fixed-shaped projection/winner math island after exact address/ownership and version admission. Eager owner/guards/clock outside; graph creation/staging/invalidation included; break-even N*(eager−replay)>creation+staging+invalidation. Never whole-Flat graph or replay stale addresses. |
| Grouped remaining telemetry | Existing `_scalar_readbacks`/native dtype grouping and several scalar ports precede this work; no blanket CPU .item removal. | Per-causal-phase compatible same-device/dtype scalars, integer counts separate (mixed fp16 may overflow). Real actual downstream consumers and no changed training order. CPU baseline/fallback, GPU timings only after real hardware. |
| Mixed raw/compressed snapshot choice | [Codec report](https://github.com/GitMaxer/lane1beta/tree/5d2774dd99677c881d367152a816d39e40c0d6fb/reports/research/native_snapshot_codec_tournament) rejected measured new-codec/old-raw speed advantage at 4×512. `generation_snapshot_budget.py` already tracks eligible independent CPU clone storage lifetime and performs all-or-none raw admission per snapshot. | No new implementation in this tranche: exact current per-storage inventory, measured fresh same-owner pack/restore cost and alias proof first. Use selection against *remaining live* unique-storage budget with fallbacks and finalizer lifetime, never path count or equal raw hash as storage identity. Existing raw allocation policy is an exact control; no total RSS guarantee. Independent native full receipt wall, peak RSS and exact owner required. |

## A single future device protocol, no timing claims now

1. Approved free CUDA environment (user previously uses Kaggle T4; do not
   register/contact providers automatically), verified PyTorch build, CUDA
   runtime, driver, compute capability and compile arch. Pin exact active main,
   separate disposable branch/source, actual public native fixture only. Do not
   use master checkpoint or private data. Check `torch.cuda.is_available()`,
   actual capability, actual device support before proposing a CUDA test.
2. Same actual initialized owner/inputs/topology, exact current versions and
   no outstanding prediction credit. Baseline repeats and candidate arms
   counterbalanced on same host/device. Independent proof profile with actual
   source hashes, complete frames, physical tick/phase, event status, accepted
   deltas, no unexpected default or checkpoint change. No inference shortlist.
3. Measure unprofiled warm/cold wall p50/p95 and peak allocated/reserved GPU
   bytes; exact rollback, live owner/RNG, paired decisions and learned EOS.
   Separate short record_function/NVTX trace with actual host-to-device and
   device-to-host copies, API, kernel, idle and queue times. Do not sum sync
   durations with overlapped GPU execution. Do not add synchronization inside
   each inner tick just to time it; use boundary synchronization/events. No
   shape-tracing tensor retention in timed comparison.
4. Quantify measured whole operation share f, Amdahl bound
   `1/(1-f+f/s)`, compiler/graph amortization, repeat on fresh seeds and
   deployment geometry. Admission only when exact owner/physical effects and
   stable end-to-end benefit; separately scientific acquisition/retention.
   Reject any candidate that changes score order, eventless availability,
   guards, owner clock, exception contract or causes unproven stale cache.
5. Official references: [Nsight Systems user guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html),
   [analysis guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html),
   [CUDA floating point](https://docs.nvidia.com/cuda/floating-point/index.html),
   [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html).
   These support profiling methodology, not proof of speed on Ziwago.

All directions retain original physiological actuation. The user explicitly
deferred hardware integration until project stability; no `neuromorphe`
changes or chip qualification here.
