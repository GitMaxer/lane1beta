# Wave38 — exact sampled leaky diffusion, action clock and thalamic owner admission

Parent: `6a7390794a336a9ba889dcb72b88261a53503225`. Small actual CPU owner experiments; no G3 or GPU execution.

## Stochastic action dynamics

For one eligible accumulator before a sampled stop/commit, the existing drift is affine in the accumulator and deterministic in the other low-pass states, with leakage λ (s⁻¹). Given continuous additive diffusion σ, the exact held-input endpoint variance is
`q = σ² dt [-expm1(-2λdt)/(2λdt)]`, or σ²dt at zero leakage. The old implementation integrated the mean exactly but drew Brownian noise for the full interval without decay. This materially inflated variance on coarse/high-leak intervals. The revised solver uses the exact integrated diffusion variance, stable at short intervals and the zero-leak limit. Draw count, eligible channel masking, stop/hold rules and default sigma=0 are unchanged. This is the sampled endpoint distribution, not an exact continuous first-passage simulator; no claim that threshold crossing times are subdivision invariant.

Controlled public gate, 256 independent active channels, fixed seed20, drift=0, σ=.02, threshold10, no commit. λ=1000, dt=1s: observed sample variance old 4.1656710e−4, new 2.0828355e−7; analytic endpoint2e−7 and exact same sampled normal draw scaling, old/new 2000×. At λ=50/s, total100ms: observed coarse old4.16567e−5 vs new4.16548e−6; ten10ms substeps old7.55820e−6 vs new4.77769e−6 (independent endpoint sample, analytic3.99982e−6). The finite sample cannot establish exact empirical distribution but the analytic formula and same-generator tests do. Default deterministic 1200-step action state SHA exactly equal across independent processes: `8dcd61c320059022176ecb1f74ba61cc21245d83e40cfe83349f13e886e6cd1b`.

Primary: Uhlenbeck & Ornstein [1930](https://doi.org/10.1103/PhysRev.36.823); Särkkä & Solin [Applied Stochastic Differential Equations, Ch.6](https://users.aalto.fi/~ssarkka/pub/sde_book.pdf); Usher & McClelland [leaky competing accumulator, 2001](https://doi.org/10.1037/0033-295X.108.3.550). These motivate correct numerical propagation; this implementation is not claimed to be a full biological replication.

## Physical owner admission

Invalid restored action accumulators, pathway state, critic weights, clock/ID, counters and pending age/action/ID now reject before elapsed time, RNG or decision changes. A Boolean restored ticket cannot be settled as integer1 or deliver chemistry credit. Positive ms values that round to zero seconds and clocks too large to represent a step also reject. Prevalidate transition finiteness. New scans add actual cost; no performance gain claimed.

Thalamic owner faults reproduced: malformed FO base gate/spindle consumed the one-shot phrase boundary and poisoned relay; mixed dtype TRN inputs or bad connections left partial DC/activity state; open HO invalid GEMM or weights published winners/release before failure. Candidates now stage and validate before committing recurrent state and telemetry; FO gate shape/range/device and candidate finite evidence checked. Huge but finite TRN vigilance above representable squared range uses the mathematically equivalent reciprocal limit rather than raising after writes; ordinary coupling arithmetic unchanged. Mixed incompatible dtypes still reject, not silently promoted into a new native state. No new spindle wiring or FO/HO/TRN policy.

## Verification

- 14 new action tests (13 demonstrated owner/model failures on pinned parent, one analytic subdivision test requires the new helper), including exact same-generator variance and clock/ticket admission.
- 9 new thalamic tests: 8 parent failures, one extreme-saturation control already passed old; all candidate passes. Final focused union 186/186 CPU tests passed.
- A broader preliminary run included five pre-existing failures independently reproduced on exact pinned parent: two outdated VTE AST structure assertions, one stale phrase-marker AST assertion, two missing neuromodulatory reference in legacy training fixtures. They were not altered or counted as new regressions.
- No proof of new GPU performance or of useful language generation.

One-thread paired isolated deterministic 7-action64-context CPU gate, 8 alternating 100-call process-time repetitions: medians 591.7→905.5µs (1.53× cost), all numerical owner tensors exactly equal. Shared machine noisy (paired ratios .93–4.65); distinct-process wall timings were particularly confounded and are not an acceleration estimate. Keep state-neutral guard for correctness; GPU relay guard synchronization cost remains unmeasured.
