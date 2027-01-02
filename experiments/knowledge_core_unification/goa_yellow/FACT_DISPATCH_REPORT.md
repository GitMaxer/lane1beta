# Explicit observation-only FAST dispatch

A general logical question must still evaluate all applicable competing
laws through the ordinary bounded GOA operators. This optional direct route
requires caller-selected `FactOnlyQuery(..., intent="observed_fact_only")`,
exact subject and typed role, and a current explicitly complete authorized
declaration catalog. It never uses statistical/64D similarity to guess a
fact identity. Non-observation intent refuses before lookup.

The route uses one current indexed HKB observation-slot lookup, validates
exact row IDs and source/context/generation provenance atomically, distinguishes
observed, missing (open world) and functional conflict. It exposes **all**
direct-head competing Law keys, even stale or guard-inactive, with
`laws_evaluated=False` and `logical_conclusion_qualified=False` in every
result. It never claims logical uniqueness, support, or that a conflict or
missing observation has been resolved. Competitor, row, node and pooled
budget limits refuse/defer without partial evidence or a hidden competitor
list. No HKB write, geometry, native activity or execution authority.

Independent current exact-slot replay checks all rows/status/provenance and
complete competing head inventory on the trusted local immutable catalog.
An optional external raw-catalog verifier independently checks the complete
explicit declarations and current pin instead of trusting an index. Both
reject false logical qualifications and omitted competing laws.

## Reproduction

Pinned actual external HKB Ultimate core a262b357b, SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.

```sh
GOA_HKB_ULTIMATE_CORE=/path/to/core.py python -m unittest goa_yellow.test_fact_dispatch
python -m goa_yellow.benchmark_fact_dispatch --hkb-core /path/to/core.py --json fact_dispatch_metrics.json
```

Six contract tests, including non-observation refusal, active/inactive/stale
competitors, live functional conflict and same-value independent sources,
open-world missing, stale snapshot, tampered sources/status/competitors,
and exact cap boundaries. 72 fresh actual HKB Maps in six strata (missing,
single, duplicate-source, conflict, 16/128-value nonfunctional slots);
0–16 direct competitors,32 irrelevant declarations and 0–1000 irrelevant
observations. 3,456 equal-cap comparisons, zero wrong definitive outcomes.
Independent external raw-catalog/current observation verification 72/72,
tampered receipts rejected 216/216.

## Strong comparison

The generic control uses smallest generic extraction (one role,
one exact subject, depth1, no navigation or domain dispatch table), exactly
the same intent/catalog admission and independent fact replay. Warm starts
from a current already authorized catalog (common setup excluded from both).
Cold raw includes identical caller pin preparation and complete issuance,
read, and independent raw complete catalog verification for both.

| Warm cap | FAST qualified observation slots | Generic |
|---:|---:|---:|
|32|18/72|9/72|
|48|36/72|36/72|
|64|36/72|36/72|
|96|57/72|57/72|
|256|60/72|60/72|
|512|72/72|72/72|

Unrestricted warm median 58 vs 61 logical work (3 units, -4.9%).
Cold raw median 1851.5 vs 1854.5 (~0.16%); cap2048 both51/72, cap4096
both72/72. No meaningful cold savings. Pure upstream bare lookup lacks the
exact receipt and independent verification contract and is not the measured
comparator. This is a narrow, small optimization for **explicit** observation
intent on an existing catalog, not a justification for learned automatic
bypass or for dropping competing rules. Keep optional/default-off.
