# Wave38: CPU sparse Mesh projection, explicit research opt-in

Pinned base `6a7390794a336a9ba889dcb72b88261a53503225`. No G3, GPU, Kaggle, learned weights, native clocks, or training rule changed. **Default native Mesh remains dense.**

## Exact local formulation and activation boundary

The existing `CorticalSynapticMesh.integrate` forms `source_events [Z,B,P,K]` for all source-neuron × edge slots and then scatters into `[Z,B,P]`. The opt-in `_project_zonal_events(..., allow_sparse=True)` can compress only active positive sources and scatter their K edges to flattened destination `((zone*B + batch)*P + target)`. `torch.nonzero` provides lexicographic row-major source order; flattening preserves the historical source/edge order within each destination row, including duplicate targets. With finite nonnegative weights and finite spikes (validated by `integrate` before this private helper), skipped zero terms cannot change the +0-initialized accumulation or its rounding of positive nonzero addends. Signed zeros, duplicate targets, very different magnitudes, and finite overflow are tested.

Guard: ordinary canonical contiguous CPU FP32 spikes/weights and int64 targets, no gradient requirement, standard FP32 default dtype, B≥4, ≥65536 potential edges, ≤2^20 source positions, 2% or less raw nonzero count. Cheap strided sample can only reject the shortcut; full count and all-target/weight validation are required before sparse dispatch. Nonpositive/negative spike count is conservative since original clamps negative to zero. All source/target geometry, out-of-bounds destination checks, invalid weights, default dtype, dense batches and B=1 retain historical path. No new state, cache, persistent flag, or copy of trained weights. `integrate(..., sparse_projection=False)` default is unchanged; research callers may explicitly set True. CPU-only; GPU/CUDA paths unchanged. Eligibility, recurrent field, winner selection, chemistry gains, telemetry, clock, and population owner publication unchanged.

## Verification

Directed source/reference cases: Z16/P1024/K4 and B1/4/8 with activity rates 0,0.1%,1%,2%,10%; duplicate destinations, signed zero, nonpositive events, negative/nonfinite weights fallback, invalid target and default dtype exceptions, strided input fallback, finite product overflow. Order-sensitive duplicate additions with large dynamic range verified over 1/2/4 CPU threads (extra direct exploratory run also passed 8 threads). Actual `CorticalSynapticMesh.integrate` 8 physical binary-spike ticks B4, duplicate destination fixture, opt-in versus independent historical dense method; all event/eligibility tensors raw bits, telemetry and complete exported runtime SHA equal; persistent owner tensor version deltas and rebound population owner version equal. Test explicitly verifies helper called sparse route and default dense. No real G3 or useful generation claim.

`OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_wave38_perf_mesh_projection.py tests/test_wave11_mesh_eligibility.py tests/test_wave34_mesh_delivery_audit.py tests/test_mesh_ne_surprise_gain.py tests/test_scalable_mesh.py` (Torch 2.16.0+cpu). Final broad suite **45/45**, including 27 newly directed tests; final actual binary-spike fixture rechecked separately (1/1).

## Timing and why not enabled by default

Extremely contended cloud host: 2-thread repeated-block timings varied even when B1 executed identical dense path. Initial prototype and two-thread timing were therefore inconclusive. To reduce thread scheduling noise, additional 1-thread per-call alternating benchmark on final reject-probe path (before explicit opt-in wrapper; same arithmetic) measured median process CPU ms over 60 paired projection calls and 20 paired complete Mesh ticks; synthetic uniform positive event amplitudes and density, no CUDA. 

| Entry | Old→new process ms | Ratio |
|---|---:|---:|
|Projection B1 1% (unchanged dense)|.31042→.30212|1.03× noise control|
|Projection B4 0.1%|1.15004→.58106|1.98×|
|Projection B4 1%|1.26422→.78406|1.61×|
|Projection B4 10% dense fallback|1.29532→1.29039|1.00×|
|Projection B8 0.1%|5.21682→1.16511|4.48×|
|Projection B8 1%|7.45360→5.34509|1.39×|
|Projection B8 10% dense fallback|4.33014→5.06336|0.86×|
|Complete Mesh B4 1%|13.29978→13.51469|0.984×|
|Complete Mesh B8 1%|41.36319→44.85131|0.92×|
|Complete Mesh B4 10%|21.92765→15.90228|1.38× noise/fallback|
|Complete Mesh B8 10%|10.31838→10.18131|1.01× noise/fallback|

Earlier 1-thread repeated-block, without cheap probe, complete Mesh B4/1% 20.960→17.449 ms (1.20×), B8/1% 43.968→28.059 (1.57×); B4/10% 26.818→30.126 (0.89×). Contradictory overall timings demonstrate contention and/or cost tradeoff. No reliable complete Mesh speedup, **no default activation**. Even identical dense fallback can vary substantially. Isolated sparse projection benefit in eligible cases is evidence only for requalification in a stable environment. No native B1 speedup, no GPU performance claim.

## Primary research and cost model

At Z16/B4/P1024/K4, dense source_events alone 262,144 FP32 values =1 MiB, plus expanded target index representation when reshape materializes, output and ancillary tensors. 1% source activity is approximately 655 sources, 2620 edge additions versus 262144 dense additions; selected `(z,b,p)` indices ~15.4 KiB plus 2620 FP32 events ~10.2 KiB, destination int64 ~20.5 KiB, and gathered weights/targets. Guard must still scan full weights (~256 KiB) and targets (~512 KiB) and density. B1 does not amortize scan and allocation; keeping dense is rational. Real speed depends on spike amplitude distribution, density and locality, duplicate destination pressure, thread scheduling, and whole tick fraction. Measure allocations and replay actual trace distributions before promotion.

- [Brian2CUDA original paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9660315/) distinguishes clock-driven neuron/synaptic integration, event-driven synapse effect delivery and explicit delay buffers. Active spike lists rely on atomic counters and may sacrifice coalescing; this is a reason to consider event layout, not to skip physical clocks/chemistry or overwrite native scheduling. Current Lane1 sparse computation removes only zero additions; all ticks preserved.
- [PyTorch scatter_add_](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.scatter_add_.html) warns CUDA nondeterminism, and empty index may omit error validation. This is why every target is validated before selecting sparse branch and no device CUDA branch is introduced. GPU future kernel needs stable within-destination source/edge ordering, not nondeterministic atomics or newly reassociated sums. `nonzero` on CUDA can require host-device synchronization; avoid generic per-event Python and profile compact queue semantics.
- [Collapse or Preserve, 2026](https://arxiv.org/abs/2603.13810) reports several unstructured sparse SNN strategies losing to dense kernels and data-dependent tradeoff between aggregating rate-code time and preserving event timings. Their temporal collapse would not be an exact native Lane1 operation; we use the negative result as motivation to qualify sparse density dispatch and retain temporal order. No paper's model speedup is claimed for G3.
- [ExSpike 2026](https://arxiv.org/abs/2606.20414) studies specialized sparse event compression/dataflows, and [SparseForge 2026](https://arxiv.org/abs/2611.01611) studies hardware-exploitable neuron pruning and incremental spike encoding. These are external research directions, not direct substitutions for learned Lane1 connections. A future stable T4 trial should measure active sources/edge count, compact list bytes, collision distribution, allocations and actual CUDA events plus wall clocks; use exact fixed-seed native state and per-component receipt, with no pruning or temporal collapse. Hardware coalescing/sparse structure changes must be proven independently before native activation.
