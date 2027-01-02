# Practical bounded nested AND/OR external-evidence scheduling

## Scope and objective

Same-call current strict independently verified minimal evidence obligation
frontier only, obtained internally. No prior receipt/result/base can be
supplied as authority. An evidence plan is an AND multiset of external
verification requirements, and each target route has OR alternatives.
A requirement needing n fresh independent observations of the exact same
actual proposition is encoded as symbolic prefix atoms (actual requirement
kind/proposition, ordinal1..n), **not future source identities**. A union of
plans shares actual prerequisite groups by maximum multiplicity per
proposition/kind, not sum; all new external groups must be mutually independent
and distinct from known local groups. Actual current shape receipts, use
labels and future verification constraints are retained.

Caller may provide exact current target route keys and positive integer
utilities. Otherwise equal utility per actionable route. A route is counted
once if ANY complete alternative is covered; objective maximize conditional
utility under number-of-external-observations cap, then minimize unique
observation count, deterministic tie. Already independent, caller excluded,
impossible and unaffordable routes are not invented as new outcomes. Fit
revalidation-required alternatives are excluded from immediate conditional
utility by default; explicit include flags external fit revalidation and
does not claim immediate support. Unit observation count is not actual
external availability, cost, time, source authenticity or physical energy.

Exact union search explores feasible unions of complete OR alternatives;
strong component factorization separates routes that share any prerequisite
atom, computes exact local cost/utility Pareto frontiers and merges by
bounded knapsack. Strong greedy control selects marginal conditional utility
per added observation, exact integer ratio, and removes obsolete
prerequisites. All selected union counts and actual covered alternative
choices independently reconstructed before final exact current pin
verification. Exact-mode cap exhaustion does not claim optimality or emit a
partial unqualified schedule. No HKB write, auto-revalidation, source
invention, external outreach or execution.

## Reproduction and tests

Actual external pinned HKB Ultimate core a262b357b, SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.

```sh
GOA_HKB_ULTIMATE_CORE=/path/to/core.py python -m unittest goa_yellow.test_nested_evidence_schedule
python -m goa_yellow.benchmark_nested_evidence_schedule --hkb-core /path/to/core.py --json nested_evidence_schedule_metrics.json
```

Six actual tests: exact shared OR/AND route scheduling vs independent
exhaustive count vector; strict pairwise same-proposition multiplicity2
shared across two head-source routes (2 observations, not4), actual synthetic
external union revision supports both; disjoint actual nonfunctional relation
components; explicit weighted targets/greedy feasible bounds; default
revalidation gating, actual stale refusal after explicit conditional
revalidation-included union; exact pooled cap and unknown/conflict no schedule.

36 fresh actual HKB Maps in six families (shared-head prerequisites,
disconnected OR values, common prefix, strict pairwise multiplicities,
revision-required, explicit weighted targets), four observation budgets
1/2/4/6,144 independent exhaustive count-vector oracle checks. 3,024
equal total comparisons,144/144 final exact flat/factored optimum parity,
zero wrong definitive outcomes. Every complete selected exact schedule
checked under actual oracle objective. Actual synthetic external union
revisions:30/30 unaffected-fit observed unions support all covered route
diagnostics;3/3 revalidation-included query-scope revisions correctly refused
stale law declarations (no auto refit/re-pin).

Across unrestricted exact schedules, summing the separate chosen per-route
AND plans would request710 external observations. Shared prerequisite union
requires329 (-53.7%) for the same597 conditional weighted utility. This is
a real exact plan-set count, not measured external observation acquisition.

## Strong optimizer comparison

All arms charge the exact same current independently verified obligation
planner, caller authorization/issuance and final pin plus their scheduling
search. Flat exact union is a strong global search, not naive per-route
separate scheduling; greedy also shares prerequisite masks.

| Total cap | Component exact certified | Flat exact certified | Greedy feasible (not certified) |
|---:|---:|---:|---:|
|8192|108/144|102/144|112/144|
|16384|142/144|128/144|144/144|
|32768|142/144|132/144|144/144|
|65536|144/144|136/144|144/144|
|262144|144/144|138/144|144/144|
|10000000|144/144|144/144|144/144|

Unrestricted median end-to-end logical work4,426 component vs5,243.5 flat
(-15.6%); disconnected OR4,915 vs7,842.5, weighted4,402.5 vs6,474.5.
Component factoring on a single connected shared-head, common-prefix or
pairwise component adds overhead and is slightly worse than flat search.
Strong greedy unrestricted median4,317 and same597 weighted utility/329
observations as exact on this panel; no observed quality advantage of exact
over greedy here, only optimality certification and guaranteed objective
within the finite emitted plan set. This negative is retained. Conditional
external evidence scheduling is optional; no verified HKB support, native
geometry, actual source availability or autonomous external action claimed.
