# Wave33: verified local volume chemistry and reward admission

Base: `2f5e76a`. Scope is `ziwago/chemistry/volume.py` and
`ziwago/organism/physiology.py`; no alteration to native anatomical
parameters, learning rule, source gain policy, default H2S wiring, sleep
state machine, external trainer, weights, or G3. All results are CPU.

## Repairs

1. **Finite positive diffusion coefficient**. A configured `no_d=1e-300`
   previously constructed an all-NaN Gaussian because the denominator
   rounded to zero in FP32, including at the kernel centre (0/0). Construct
   only extremely small kernels in FP64 before narrowing. The ordinary
   kernel keeps identical FP32 arithmetic. Test: radius 2 gives the delta
   kernel, and a centered emitted impulse remains local.
2. **Held-source integral**. For a held drive over dt,
   `c(t+dt)=c(t)*exp(-dt/tau)+q*tau*(1-exp(-dt/tau))`.
   On the original implementation, `tau=1e30, dt=1` loses both NO and H2S
   sources completely. For `dt/tau<1e-8` specifically, use `expm1` and the
   cancellation-resistant integral `dt * (-expm1(-ratio)/ratio)` with
   the continuous limit dt at ratio zero. This also avoids narrowing an
   enormous intermediate tau into a low precision tensor. Ordinary steps
   retain the historical operation order and rounding. 2-AG receives the
   same small-ratio handling. H2S accumulation and occupancy formula are
   otherwise untouched.
3. **Atomic field validation across precision changes**. Previously a
   negative FP64 value could become negative zero at FP16, and 2-AG above 2
   or ejection above 1 could round exactly to the bound before checks.
   Validate the original values when dtype differs, then validate the
   converted candidates as already done. No partial field or shape
   replacement on rejection.
4. **Reward admission**. The pre-existing Python clamp could hide NaN
   signed reward DA or 5HT and record a plausible impulse; extreme finite
   custom positive gain/limit could also produce an infinite recorded
   signed change. Validate the existing two axes, gain and limit and the
   new finite receipt before modifying either axis or ledger. Finite RPE
   continues to saturate at the existing bounds. No claim about atomicity
   of unrelated upstream application state or unrelated corrupt axes.

## Exact work reduction

On CPU dense real volume fields, extrema suffice to certify finite and
bounded inputs (PyTorch aminmax propagates NaN). Replace repeated
full-field mask scans and scalar reductions with min/max, retaining the
finite-first error precedence. Reuse the Ca maximum to determine
whether NO exists, avoiding the emission cast/multiply entirely when
inactive. The CUDA packed path retains its existing bounds reductions;
it only skips forming the emission vector when the packed predicate is
false. No CUDA performance data.

Independent old-module vs new-module comparison: 480 transitions,
bitwise-equivalent tensors for all five fields (NO, H2S, 2AG, attractor
duration, ejection); FP16/BF16/FP32/FP64, B=1/2, widths=35/16384 (half
types at 35), 0.1/1/10/201 ms, quiet and emitting Ca, CPU and simulated
packed dispatch. This is native volume entry-point parity, not a G3
checkpoint assertion.

CPU isolated benchmark, PyTorch 2.16, OMP/MKL threads 2, B=1 N=16384,
10 alternating repetitions of 100 calls after 20 warm-ups, medians:

| condition | base ms/tick | patched ms/tick | speedup |
|---|---:|---:|---:|
| Ca below threshold | 2.33059 | 0.93560 | 2.49x |
| emitting Ca | 5.34261 | 2.06486 | 2.59x |

Shared machine workload can affect absolute timing; no total-organism or
GPU acceleration claim.

Thirty added tests: baseline 20 failures / 10 passes; patched 30/30
pass. Ten passing baseline controls cover existing valid rejection and
saturation behavior. Integrated native volume H2S tests (default-off,
prior-tick field, fixed weights, and ablation) were included, not merely
unit-level mocks.

## Scientific decision: do not confuse source spreading with physical diffusion

The current one-dimensional volume kernel spreads newly emitted NO
over neighbours, then each cell's NO decays independently. In a source-free
interval, `C_i(t)=exp(-t/tau)*C_i(0)`: the ratio-normalized spatial shape,
its normalized second moment and all relative zonal peaks remain
invariant (until the existing LTP normalization floor applies).
That is *not* an evolving diffusion PDE. For an unbounded line a true
reaction-diffusion impulse would gain variance `2 D t` under diffusion
while mass decays exponentially. Real source geometry can change the
effective sphere of influence; the index-based voxel geometry is not
calibrated biological space.

Primary sources for future independent ablation:
- [Wood & Garthwaite, 1994, diffusional spread model](https://doi.org/10.1016/0028-3908(94)90022-1):
  source lifetime, source superposition and space matter.
- [Garthwaite, 2016, synaptically localized to volume transmission](https://pmc.ncbi.nlm.nih.gov/articles/PMC4704503/):
  source size and receptor binding alter the predicted range; no
  universal 100 μm kernel follows from NO identity.
- [Schweighofer & Ferriol, 2000, diffusion and learning simulation](https://doi.org/10.1073/pnas.97.19.10661):
  a volumetric learning rule can change credit propagation in a specified
  cerebellar model, not proof for Lane1 cortex.
- [Activity-dependent sulfhydration and D-serine, 2017](https://doi.org/10.1089/ars.2016.6936),
  [H2S/polysulfides, D-serine and hippocampal LTP, 2023](https://doi.org/10.1038/s41598-023-44877-y):
  support investigating a bounded D-serine/NMDA linkage, but neither
  calibrates Lane1's unit half-saturation, H2S timescale, cortical
  topology, or plasticity gain. Keep Wave32 H2S default off.

Potential future isolated experiment: with actual geometry specified,
compare current frozen source blur against a nonnegative conservative
diffusion operator (first measure mass/second moment/zone-boundary leakage,
then native replay/retention). Keep source rate, decay, initial state and
exact organism identity fixed. Compare absolute occupancy
`C/(K+C)` versus current relative LTP gain only in an explicit ablation;
the existing relative peak is not an absolute concentration. Do not
activate or retune either scientific hypothesis until measured native
response and nondegradation evidence exist.
