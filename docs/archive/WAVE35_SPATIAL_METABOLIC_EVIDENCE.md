# Wave35 — spatial admission and time-aligned metabolic cost evidence

Base `179baf4829ecf7534af869e1781efa995bdfff88`. All tests CPU; exact G3 not loaded, GPU not launched. No changed learned weights or activation of experimental live policy.

## Reproduced defects in actual integrated native fixture

Geometry validation admitted malformed zonal index dtype, malformed recurrent index geometry, and fanout edits; the subsequent actual step raised after chemistry tick advanced to 1 (full state SHA changed, fail-stop latched). A fractional column count also made its way past the old cache and failed after physical advancement. More importantly, duplicating one interior L5 index while preserving first index and shape was silently accepted and redirected the deep population. The cache's `int()` stamp even conflated whole-number float counts with real integer geometry. The fix validates exact positive integer dimensions and fanout, long map indices, aligned shape/dtype, and exact contiguous lower-third deep span as defined by the constructor. Cache includes type-aware stamps and fanout, so normal cached hits do not scan rows anew. Valid configurations unchanged. Invalid previous physical load/calcium or fractional/future/missing source tick is now refused before action-context or meta-priority publication; legacy absent receipt requires the existing explicit migration. Measurement copy is staged to CPU FP64, no new state. This is local admission, not a general all-owner transactional guarantee.

Tests 17 new: 16 fail on baseline, one nonfinite gradient control already passed. Combined spatial/metabolic/rollback tests 88 passed, including correction of a stale original test mock (`xt_prev=None` on the limbic stub) without weakening assertions. All new tests pass, no change to default topology. Additional metabolic ledger tests 7 passed.

## Exact held-load gross ATP accounting (observation only)

Actual physiology uses `dA/dt = r(1−A) − βA`, `β=b·L_eff`, with fixed phase-dependent recovery `r`, effective measured load held over one interval, and ATP fraction A. Thus `k=r+β`, `a_eq=r/k`. The model's gross use is `U=β∫A dt` and recovery is `R=r∫(1−A)dt`. Net change `A_end−A_start=R−U` can be small while both gross fluxes remain material; treating net change as total consumption is wrong.

The offline `tools/probes/metabolic_delivery_ledger.py` computes φ = `(1−exp(−k dt))/k`, ψ = `dt−φ` with stable small-q series; use `∫A=A0 φ+a_eq ψ`, `∫(1−A)=(1−A0)φ+(β/k)ψ`. It uses full-precision captured ATP before/after, rejects a phase transition without a segmented trace, requires contiguous physical source receipts, independently checks endpoint residual, confirms mesh snapshot ATP/load after the native float32 projection, and joins *previous* frame delivery to the subsequent interval's actually applied load. First interval has no attributable previous frame; final frame's cost remains unobserved, and zero fresh denominators return unavailable. A missing, nonconsecutive or mismatched observation is not converted into zero. Exact state SHA before and after the read-only audit is preserved. Quadrature tests compare with independent numerical integration over durations `1e-8,1,25,100` and distinct start ATP/load, not just net difference.

Actual tiny native CPU (2×32, 16 physical ticks, synthetic stimulus seed89, fixed two-zone route, no live training). 15 paired source intervals. Maximum reconstructed endpoint residual `2.22e−16`.

| Zone | Integrated effective-load·ms | Gross modeled ATP use | Gross modeled replenishment | Prior fresh final delivery count | Gross use / prior fresh destination |
|---|---:|---:|---:|---:|---:|
| 0 | 114.558366 | .0226511791 | .0000319126 | 45 | .0005033595 |
| 1 | 114.394858 | .0226192174 | .0000318660 | 113 | .0002001701 |

Gross load essentially equal, delivered counts differ by 2.51× and normalized gross use / fresh delivery by ~2.51×. **Synthetic stimulus on actual tiny organism, not G3.** Fresh destination counts do not measure semantic information, and the ATP fraction is the organism's model units, not joules, physical ATP molecules or T4 electricity. No claim one zone is unnecessary; it could provide important recurrent/cognitive functions. Raw data in `wave35_metabolic_delivery_cpu.json`.

## Scientific extension

- Use matched-state interventions at exact G3 with same semantics, route constraints, held-prefix target/foils, and measure **incremental model use and incremental fully verified content/role margin**. Keep non-communication basal cost and recurrence load separate; calculate Pareto frontier, not quotient of noisy ratios. Never remove zone/edge based on observational count or ratio. Evaluate all-zone energy corridor and retained independent knowledge. Include recurrent-only time, denominator/eventless, physical wall time, memory, throughput; no assumed conversion to hardware joules.
- Attwell & Laughlin 2001 [energy budget](https://pubmed.ncbi.nlm.nih.gov/11598490/) and Howarth, Gleeson & Attwell 2012 [updated cortical and cerebellar budget](https://pmc.ncbi.nlm.nih.gov/articles/PMC3390818/) quantify distinct physiological signaling expenditures. Their biological power ratios cannot be copied to this abstract digital physiology; the transferable insight is component-specific accounting instead of raw spike counts.
- Laughlin et al. 1998 [metabolic cost of neural information](https://www.nature.com/articles/nn0598_36) studies nontrivial costs of transmitting information. Use native verified semantic effects, not spike count as a surrogate for bits.
- [Distinct eligibility traces for LTP and LTD in cortical synapses](https://pmc.ncbi.nlm.nih.gov/articles/PMC4660261/) and [Cascading eligibility traces, 2025 preprint](https://arxiv.org/abs/2506.14598) motivate temporally specific credit and deconvolvable delay-state representations. The Wave35 physical per-slot receipt addresses discrete identity; it is not evidence that the biological cascade method will train G3 effectively. Explore low-rank/versioned receipts, decay horizon vs accuracy and memory budget only after exact replay tests.
