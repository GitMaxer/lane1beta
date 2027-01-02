# Exact mandatory common prerequisite factoring for nested AND/OR schedules

## Exact transform

For each current connected group of actionable target routes, an alternative
AND plan is a prefix-atom mask over actual external re-observation
requirements. Each mask includes ordinals 1..n for a proposition requiring n
distinct fresh observations, not fabricated source names. The intersection C
of **every eligible alternative mask** in the component is required whenever
any one route is newly covered. Consequently:

- Explicit zero/no-pay option: if C is nonempty and not paid, no route in the
  component can newly qualify.
- Paid option: reserve |C| observations exactly once and replace every
  alternative P by P\C. Since P is covered by C∪U iff its residual P\C is
  covered by U, the residual objective is exact.
- Rebuild residual route incidence. Any disconnected residual components
  have disjoint unpaid atoms and can independently enumerate Pareto
  cost/utility frontiers, then combine with bounded exact knapsack. Recurse
  on additional mandatory prefixes. Empty residual alternatives cover
  their routes automatically **only when their required paid prefix has
  actually been included**.
- Include the zero/no-pay option beside paid frontiers, and charge ancestor
  paid atoms no second time. Exact final union reconstruction independently
  checks all chosen complete route alternatives, actual multiset counts,
  conditional utility and current exact pins.

This preserves strict pairwise repair multiplicity (common prefix can include
several ordinal atoms for the same actually observed proposition), OR
alternatives, and exact utility/minimum observation-count ties. Common
intersection computation stops when it reaches zero (further AND cannot
restore an atom). Connected residual subcomponents are not redundantly
rescanned without another paid prefix. When no common exists and no ancestor
was paid, use original flat exact search. State/work/depth caps refuse rather
than claiming incomplete optimum.

The option `factored_components` is additive to the existing same-call
strictly verified nested evidence scheduler. No external plan receipt
authority, fabricated source group, guessed proposition, field write,
automatic revalidation or native support. Fit-revalidation-required
alternatives remain excluded from default immediate conditional utility;
explicit include remains conditional and externally gated.

## Reproduction and tests

Actual external pinned HKB Ultimate core a262b357b, SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.

```sh
GOA_HKB_ULTIMATE_CORE=/path/to/core.py python -m unittest goa_yellow.test_nested_evidence_schedule
python -m goa_yellow.benchmark_nested_evidence_factored --hkb-core /path/to/core.py --json nested_evidence_factored_metrics.json
```

Ten actual schedule contract tests. New cases: shared actual common
prerequisite with disconnected residual branches and one empty residual
route; explicit zero/no-pay option avoids buying a common prefix when an
independent higher-utility route consumes the observation budget; strict
pairwise repeated same-proposition two mandatory atoms; default fit
revalidation exclusion vs explicit conditional inclusion and actual stale
revision; exact cap boundary and no partial optimum. Independent exhaustive
count-vector oracle and actual synthetic external revisions; no source
fabrication in production.

## Fresh connected-component panel

30 actual fresh HKB Maps in six families (shared-head, prefix-OR, common-only
residual, strict multiplicity prefix, connected no-common, revalidation),
120 independent count-vector optimum checks,120/120 exact flat/component/
factored full optimum parity. 3,360 matched total-work trials,zero wrong
definitive outcomes. Actual externally supplied synthetic union revisions
25/25 stable-fit support of all covered routes and2/2 revalidation-included
actual stale refusal. Shared chosen observation union292 vs531 separate
observations (-45.0%) across unrestricted schedules. This union reduction is
from shared prerequisites and is identical across exact optimizers, not a
quality gain caused by factoring.

| Total cap | Common-prefix factored exact | Component exact | Flat exact | Greedy feasible |
|---:|---:|---:|---:|---:|
|8192|82/120|68/120|68/120|86/120|
|16384|113/120|100/120|100/120|117/120|
|32768|114/120|107/120|107/120|120/120|
|65536|116/120|113/120|113/120|120/120|
|262144|117/120|116/120|116/120|120/120|
|10000000|120/120|120/120|120/120|120/120|

All arms charge the same current independently verified evidence obligation
frontier, caller authorization/issuance and exact final pin, plus optimizer
work. Unrestricted all three exact arms and strong greedy have identical
484 weighted conditional utility and292 total requested observations; no
observed utility improvement over greedy and no source availability claim.

Overall unrestricted median total work6,625 factored vs6,534 flat (+1.39%,
negative) and6,574 ordinary components; median schedule-only work559.5 vs445.5
flat. Prefix-OR family shows actual reduction in scheduler work719 vs1,009
flat and1,073 ordinary components (-28.7% vs flat); median search states14
vs23,15 residual splits. End-to-end prefix-OR median6,358 vs6,315 flat
(planner dominates). Common-only, shared-head and connected-no-common
overhead remains real; strict multiplicity prefix median scheduler350 vs351
flat with fewer states6 vs8. Factored method improves certified coverage at
important intermediate caps but not average unrestricted total. Keep explicit
optional, no universal default, no claimed native efficacy.
