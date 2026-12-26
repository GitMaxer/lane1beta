# Wave33 — integrated multi-direction experimental-laboratory audit

Baseline `2f5e76a25d0b5820d60088ec9c6dff0ae8742549`: Wave32 both GitHub
workflows passed; subsequent docs-only cleanup. Six independent reviewers
and integration owner. New code was pinned and developed in separate
worktrees, reviewed and cherry-picked into one candidate. No actual
G3, GPU execution, checkpoint, weight update, native mechanism activation,
or alteration of the separately running Wave27 transfer pilot.

## Adopted changes and scope

| Direction | Confirmed defect or improvement | Independent evidence |
|---|---|---|
| [Chemistry and physiology](WAVE33_CHEMISTRY_VOLUME.md) | Very small valid Gaussian coefficient could yield NaN; long time constants lost held NO/H2S/2-AG production to cancellation. Stable narrow fallback, pre-narrowing physical state checks; reward validates existing axes and representable impulse receipts before publication. CPU min/max validation avoids full-field masks and silent NO skips unnecessary cast/multiply. | 480 matched old/new exact physical volume steps over four dtypes, two batch sizes, two widths and packed-emulation/CPU branches; isolated 2.49–2.59× at N16384. 30 new tests; 248 wider pass, 2 CUDA skips, four baseline/ordered cache fixture failures documented. |
| [Cortex/Mesh](WAVE33_CORTEX_20261226.md) | Globally learning but locally disabled dormant column aged fast weights, tags and eligibility; now follows same local protected gate as active columns. Reject NaN or malformed public tick before local clock/owner mutation; reject invalid routing evidence and prevent finite large router update from collapsing/poisoning rows. | Actual prior single dormant tick lost fast weight 1.25e-4, tag 3.50e-4, eligibility 8.00e-4. 102 passing targeted CPU tests plus one identical legacy failure; five ordinary native state SHA comparisons exactly match. New guards may add host reads; no GPU timing claim. |
| [Integrated owner](WAVE33_INTEGRATED_INTEGRITY.md) | A malformed saved hippocampal address evicted valid replay and published credit before validation; stage local replay until episodic admission finishes, preserve false store result behavior, enforce current capacity, check all cue/afferent fields. NaN reward previously contaminated baseline before physical rejection. Dwell refuses invalid ATP/DA; physical load receipts and tail continuation validate actual geometry, nonnegative observations, bounded counters and clock. Saturate bounded criticality target before exponent overflow. | Native bad address and reward now state-neutral; baseline NaN ATP formerly produced zero-cost evidence; 35 targeted pass +15 subtests; 96 wider pass and all six legacy failures reproduced on exact baseline. Seven routine plan/reward/presentation/credit receipts identical. |
| [Memory and plasticity](WAVE33_MEMORY_INTEGRITY.md) | DHT replay was double-probing and confusing ranked vs executed IDs; reuse exact search only under equivalent probe budget. Reject ghost addresses; repair valid legacy rank-one REM and preflight; reject nonfinite waking/clock evidence. Restore configured Laplace decay after dtype transitions; WM zero/negative gate checks and passive work skip. | Exact 20 native waking steps and matched-state report/output parity; DHT context 2.51×, equivalent verifier 4.76×, passive WM 2.08×, REM32 1.36× CPU. 176 pass/1 skip and follow-up 128 pass (overlapping suites, not summed). |
| [Control and homeostasis](WAVE33_CONTROL_INTEGRITY.md) | Duplicate zone labels could collide with generated identities; now unique without changing ordinary labels. Invalid restored action ticket RPE could poison learning before consumption; preflight finite candidates. Validate mutable homeostatic config/timer/sigma/elapsed factors before write; preserve limbic finite orientation under FP32 norm overflow. | 153 CPU tests, exact exported ordinary mixed-cadence controller and ten settlements. |
| [Language/trainer diagnostics](WAVE33_LANGUAGE_DIAGNOSTICS.md) | Class-level evaluation patch plan inspected instance overrides and could poison later class signatures; cache class descriptors only, local override admission, exact rollback. Use actual captured decoder features for geometry, not a reconstruction that is merely within tolerance. EOS metrics retain FP64 and use centered partition: huge equal logits no longer falsely yield p=1. | 11 focused tests + four ordered actual eval tests + two normal numerical parity checks. New bounded convex two-label family-margin diagnostic; no inference/token changes. |
| [Kernel performance](WAVE33_PERF_SYNAPSIS.md) | Restored true B1 mean for persisted synapse/physiology snapshots: singleton clone/view preserves -0 unlike historical mean (raw hash mismatch). Mixed finite scalar group silently promoted to FP16 and overflowed; heterogeneous scalar collection preserves individual float semantics. Exact sparse strided CPU coordinate gather, fresh product clamped in place; old protected decay and tile metadata version behavior preserved. | 146/146 broad CPU tests; sparse 1024² 1% mask 6.35× and 10% 3.38×, CPU/wall alternating both; resource-spend N1024 1.18× and 4 MiB temporary avoided. Dense fallback not accelerated, whole frozen-clock path not claimed faster. |

All performance results are fixture-specific CPU measurements (some
concurrent workload). Benchmark speedups are not additive, not native
end-to-end G3 or T4 measurements. New exact byte checks include intentional
signed-zero corrections. We did not optimize by weakening rollback,
disabling observers, reducing registered vocabulary or changing release
eligibility. All normal comparisons should be understood in their stated
fixture and path scope.

## Research proposals for the next native phase (not enabled in live biology)

- **Physical transport:** measured current NO equation smooths the source,
  then decays the field; a held impulse has fixed normalized spatial radius
  across source-free time. Peak absolute NO decays while normalized LTP peak
  stays one. A true conservative diffusion/reaction model and absolute
  receptor occupancy should be explicit, independent scientific ablations,
  not substitutions inside an existing G3 source. [Chemistry detail](WAVE33_CHEMISTRY_VOLUME.md).
- **Causal inter-zone timing:** a LagPLV ring invocation may not equal
  physical time when zones go dormant; characterize observed physical delays,
  support and interventions before adopting direction/delay learning.
  [Cortex detail](WAVE33_CORTEX_20261226.md).
- **Memory address identifiability:** actual block-code sampling leaves
  unsampled coordinates; the reviewer constructed exact unchanged address
  despite nonzero perturbations on EC32, DG96, CA3-64 and context32. This
  is a controlled sensitivity/blind-space witness, not a measurement of
  G3 false matches. Construct paired positive/hard-negative retrieval and
  independent source-specific retention, not automatic index migration.
- **Joint role discrimination:** for fixed unambiguous two-label
  eventful feature rows, signed features z_i and independent norm caps R,
  max worst ideal pair margin = 2R times distance from zero to convex hull
  of signed rows. Opposite-label pair distances can all be sqrt(2), yet
  shared feasible margin zero. Standalone numerical witness with explicit
  gap and no release authority. This is a stronger necessary
  representational gate before running further decoder optimization, useful
  for TRACE-FIRST v0.4 response work after exact native capture.
  [Mathematics and primary reference](WAVE33_LANGUAGE_DIAGNOSTICS.md).

## Cross-module ordinary state validation

With all six agent branches merged, the independent actual small CPU
integrated core seed29, two ticks/token, one adaptive plan and four normal
reward/presentation/credit sequences (hippocampal storage attempted on
alternating cases) matched the pre-Wave33 baseline **7/7 exact receipts**:
initial, plan, post-plan and all four training states. Final runtime SHA in
both `81438b97f536674fc2c650c9710561e3574756a409a9a20d466f959341d0f01d`.
No real G3 state used; no guarantee at unseen boundaries. Source hash
is separate and the exact G3 A–G preflight remains mandatory. Original
Wave27 is an independent pinned old-source experimental run.

Full merged contract count and source identity in canonical STATUS.
