# GOA-YELLOW — amortized regime routing across actual query episodes

## New hypothesis

Prior per-query routing incurred a decision fee large enough to break proofs
near the budget threshold. This experiment compiles a tiny numerical policy
once from the first actual local fact graph in a declared workload context
(typed objective incumbent/maximum/independent certificate), then reuses only
the selected operator across eight independent queries. No HKB facts, answers,
entities, graph copies, owner IDs or unseen topology survive compilation.
A hidden topology and/or cap shift can occur after query four. Only first
actual query-local graph features enter contextual keys; all first-query
feature scans, up to three table lookups, and four compile-state work units
are precharged under that query's cap. No model fee if table inactive
offline. Strong controls include every eligible fixed solver, per-query
context-aware shape rule and the same deterministic rule compiled once.
The gate evaluates whole episodes including the cold query and compile fee.

Pairwise FIT feedback is independently verified quality difference and
actual charged utility difference relative to FIT static anchor across the
whole episode, including first-query cost. All evaluation queries use real
HKB Map fact compatibility and the prior qualified metered solver/witness/
certificate pipeline, not synthetic reward. Independent raw-fact exact small
oracle scores final quality; it is **not** supplied to prospective drift
logic. Optional two-poor-receipt drift guard pays one observation bookkeeping
unit before each monitored query; after two poor actual receipts it falls
back prospectively, never refits from held oracle labels. For incumbent
monitoring, issued feasible witness size/graph size is a performance alarm,
not optimum-relative quality. Maximum monitoring uses actual algorithm
completion and certificate monitoring actual independently validated upper.

## Evaluation

32 episodes × 8 independently generated HKB owners = 256 queries in each
FIT, residual CAL, admission and fresh held split; four distinct seed groups
per split. Hidden stable, topology-shift, budget-shift and jointly shifted
episodes balanced within split. Novel held topology mixtures differ from FIT.
Caps initially 512/1024/2048/4096, with a predeclared midpoint reduction in
budget-shift episodes. No hidden regime, owner or true answer in policy input.
Full episode utility = mean verified query quality − .1 × total charged
episode work / total episode cap. Strict CAL/GATE quality noninferiority,
per-group regret and ≥.005 utility gain unchanged.

FIT pair evaluations (conceptual charged independent query work, not physical
ticks): incumbent/maximum each 224 paired episodes, 2,048 query executions,
864,528/864,275 work incl 21,770 compile fees; certificate 96 paired episodes,
1,024 query executions, 544,846 work incl 9,330 compile fees. Residual CAL
same pair/query counts, 960,147/960,095/587,972 work, respectively.
14 supported contextual pair estimates each incumbent/maximum and 6
certificate; **zero positive mean/safe candidates**. All tables disabled
offline, no CAL-approved switches. This is a negative supported-regime
result, not just missing FIT groups.

### Admission (256 queries)

| Objective | Gate-selected fixed static | Quality | Work |
|---|---|---:|---:|
| incumbent | plain | 249.775/256 | 128,657 |
| completed maximum | core+color | 238/256 | 91,793 |
| independent certificate | root | 214/256 | 106,991 |

All nine learned variants refused. Incumbent FIT anchor core+plain yields
249.4417/256, 105,380 work (zero model fee); core+color has the same quality,
91,793 work and highest utility .941198, but quality-first gate chooses plain
for its extra .3333 normalized quality. Maximum/certificate inactive variants
match their anchors with no compile/monitor fee, but no robust gain.

Fee amortization is a real effect for a weak context rule: maximum gate
compiled-shape 214/256 at 112,668 work vs per-query shape 195/256 at 136,528.
It remains inferior to fixed core+color 238/256 at 91,793. Thus eliminating
repeat feature costs alone does not establish a useful learned regime switch.

### Novel held (256 queries)

| Objective | Gate-selected static | Quality | Work |
|---|---|---:|---:|
| incumbent | plain | 251.0190/256 | 133,452 |
| completed maximum | core+color | 226/256 | 102,604 |
| independent certificate | root | 212/256 | 118,412 |

Inactive learned incumbent (FIT anchor core+plain) diagnostic 249.2302/256,
105,995 work. Maximum and certificate inactive reproduce selected fixed
anchors. No hidden held-based switch or model fee. All arms zero unsafe
episodes and zero per-query cap violations. Learned drift branch **not
exercised** because there were no safe alternatives; these data cannot
qualify active learned adaptation.

## Separate prospective fixed drift-control diagnostic

To test the actual receipt guard without retroactively fitting the prior
panel, a new 32 episodes / 256 queries were generated on fresh seeds and
different regime mixtures. Prior gate-selected fixed anchors frozen, no
FIT/GATE changes. Compare per-query shape, deterministic compiled shape, and
the same compiled shape with two-poor-receipt fallback; no learned model.

| Objective | Compiled shape | With drift guard | Prior fixed anchor |
|---|---:|---:|---:|
| certificate | 160/256, 164,484 work | 172/256, 158,977 | 202/256, 121,761 |
| maximum | 203/256, 132,059 | 211/256, 130,544 | 226/256, 105,406 |
| incumbent | 243.4008/256, 132,059 | 243.4008/256, 132,557 | 248.9286/256, 155,302 |

Actual prospective fallbacks: certificate14 (148 monitoring units),
maximum8 (165 monitoring units), incumbent2 (252 monitoring units).
All zero unsafe/cap violations. Receipt-based fallback repairs a weaker
compiled context policy for proof objectives, +12/+8 exact answers with
lower work, but still does not beat strongest frozen fixed controls.
No promotion or outcome-based threshold repair.

## Recommendation

Do not enable regime-learned routing; current structural operators do not
provide enough safe contextual specialization even after cold-start fee is
amortized. Keep offline empty-table bypass, explicit per-query cap and
prospective receipt-only fallback as reusable control mechanisms. The fixed
drift guard is promising for future genuinely beneficial specialized
operators, but no evidence justifies turning it on atop the already stronger
static default.

Reproduce with pinned HKB core:
`python -m experiments.knowledge_core_unification.goa_yellow.benchmark_amortized_routing`
and `...benchmark_amortized_drift_control`, with `GOA_HKB_CORE_PATH`.
Exact inherited clique source and episode/control script hashes recorded in
metrics. `test_amortized_routing.py` **5/5 passed**, including inactive
zero-fee parity, first-query compile accounting, actual episode cap/gate
invariants, oracle-label-independent drift alarm and separate prospective
control.
