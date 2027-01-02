# Exact declaration-only catalog refresh after HKB revision

## Mechanism and safety

Previous catalog handles admit complete explicit caller-authorized Law
inventories against a pinned HKB Map. A refresh plan retains only immutable
structural declaration indexes, incidence from typed role/guard-entity to
declaration key, prior type signatures, and declared fit scope/version pairs.
No factual rows, proof, grounded guard truth, geometry or answers are cached.

Every refresh requires a new exact current Map generation/context/scope pin
and the caller's full actual HKB Law tuple. Raw declaration content is checked
by key, exact equality, unique cardinality against the already independently
issued complete inventory; a matching digest alone is insufficient. Every
referenced current role and guard entity type is read again. Changed type
signatures trigger complete type validation of all affected declarations. A
well-typed functionality change can reuse the structural index, but current
fit versions still govern eligibility. Invalid role/guard composition refuses.
No fit pin is ever rewritten; stale fit pairs are diagnostic and ordinary
selection independently refuses a reachable stale declaration. Newly
authorized competitors, removals and explicit fit re-pinning change the
catalog content and require fresh issuance. Old and new current handles
remain distinct; neither admits another Map or owner/context. Grounded
guards and every actual observation are newly evaluated by nested reasoning.

`prepare_catalog_refresh` and `refresh_catalog_exact` are optional local
engineering operations. A partial failure returns no new handle. The
ordinary fresh issuance remains the strongest default; refresh is not an
authentication boundary or HKB/native execution permission.

## Reproduction

Pinned actual external HKB Ultimate core a262b357b, SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.

```sh
GOA_HKB_ULTIMATE_CORE=/path/to/core.py python -m unittest goa_yellow.test_catalog_refresh
python -m goa_yellow.benchmark_catalog_refresh --hkb-core /path/to/core.py --json catalog_refresh_metrics.json
```

Nine dedicated actual tests, including wrong generation/owner/context, forged
same-digest declaration replacement, duplicate/omission, new or removed
competitor, stale fits and explicit re-pin, valid/invalid current role and
guard type changes, all exact work-cap boundaries, repeated refresh, and
actual current nested guard behavior changing conflict to conditional result.

48 fresh actual independent Map sequences, eight snapshots each (384
snapshots, 336 transitions), 768 equal cumulative work comparisons, zero
wrong definitive outcomes. 768/768 current selections identical to fresh
issue, including 672/672 independently verified current closures and 96/96
reachable stale refusals. 264 unchanged declaration refreshes, 72 automatic
**rebuild requirements** due to newly supplied changed declarations, 48
affected role-dependent law revalidations. No automatic re-pinning and no
stale result reuse. Independent bottom-up oracle and actual current witness
verification on all counted non-stale nested results.

## Results

All cumulative work includes caller pin preparation and exact admission,
one-time refresh plan setup (and re-preparation after changed declaration
catalog), bounded selection, materialization, nested reasoning and actual
current witness verification. Fresh issue receives identical new map/laws/pins
and proof budget. Stable sequence = eight snapshots with unchanged declaration
inventory, actual query/other-scope recollections and revisions. Mixed =
competitor addition/removal, well-typed schema change, actual fit scope changes
and explicit caller re-pinning.

| Eight-snapshot regime | Fresh median total | Refresh median total | Difference |
|---|---:|---:|---:|
| Stable inventory | 29,584 | 25,863 | -12.6% |
| Mixed inventory changes | 28,508 | 29,291 | +2.75% |
| Combined | 29,122 | 27,537 | -5.44% |

Stable coverage at cap65,536: 352/384 ordinary current nested outcomes vs
336/384 fresh. At cap4,096: 55/384 refresh vs 72/384 fresh (setup cost).
Mixed coverage at cap4,096: 48/288 non-stale outcomes vs 71/288 fresh; cap
131,072 both 288/288 non-stale plus 96/96 explicit stale refusals. Mixed
unrestricted has no gain; all failed/over-budget opportunities counted.

Admission-only stable median by unrelated declaration count 0/64/256:
fresh3696/24752/94768 vs refresh3603/21031/77119. Mixed inventory
fresh3729/24791/94811 vs refresh4384/25574/94218. This explains why
long-lived larger unchanged catalogs may benefit and frequent updates do
not. Keep optional/default-off and do not claim new logical capabilities or
native efficacy.
