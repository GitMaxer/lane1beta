# Wave18 — exact matrix residual sharing, vector full sort vs bounded top-two partition

**Disposition:** retain dense shared vector residual + stable full sort as candidate-only engineering optimization. Partial top-three partition is exact-guarded but no robust performance benefit at tested 32–128 roster; do not add complexity as default. Proof serialization dominates further gains. No training/promotion/runtime changes.

## Design
Reuses exact existing Wave14 expert policy and Wave17 current compact training lineage, no new fitting. Fresh three independent held source query owners 69101/03/09 (D256,512,256), extended registered source anchors only; actual independent context/role descriptor rosters 32→64→128 each, every added descriptor independently attested by two actual source witnesses. Immutable dense matrix contains derived numeric projections/masks and exact source proof tuples, not raw source fields; compared old current compact scalar per-descriptor stable sort, strong vector complete scan + stable full sort, and full-vector top3 partition (not beam/pruning). Every current source roster member scored, exact source state/lineage and marker proof mandatory. Unknown/partial/conflicting required descriptor refuses before ranking. Deterministic identity order and conservative IEEE-754 error boundary forces entire scalar exact rank for uncertain order or decision. See `NUMERICAL_BOUND.md` for explicit supported domain/slack. No approximate candidate authority. All live interfaces use explicit validation/refusal, -O unit suite.

## Held evaluation
3 worlds ×3 roster sizes ×22 marker queries = **198 full canonical source-proof wires exactly equal** for old compact, vector sort and vector partition (396 pairwise proof comparisons). 1,584 scalar-vs-vector top-two ranked item identities exact; max distance discrepancy 2.78e−17. All 162 artificial cutoff/nextafter tests on actual source rank thresholds invoked scalar fallback and exact original decision (diagnostics only, policy never changed). Main random held ranking differences far from boundary, all 792 expert evaluations certified vector; actual exact-duplicate and distinct near-duplicate source fixtures force boundary fallback and refuse. Old known access labels correct 31/36 at roster32,25/36 at64 and128, zero wrong candidate admissions on this small controlled fixture; additional source competitors increase abstention, no accuracy promotion. Unknown/mixed/splice negatives included. Four sizes in earlier Wave17 not reused as held labels here.

### End-to-end current marker + source lineage + complete proof canonical encoding
| descriptors/factor | old compact median ms | vector stable full sort ms | vector top3 partition ms | median proof wire B |
|---:|---:|---:|---:|---:|
|32|2.319|1.882|1.966|19,688|
|64|3.095|2.220|2.276|38,696|
|128|7.083|4.483|4.469|76,880|

Warm score-only benchmark (same qualified source marker and matrix, no proof encoding, 128 repeated diagnostic calls):
| roster | scalar stable µs | vector stable µs | partition µs |
|---:|---:|---:|---:|
|32|464.76|74.28|70.34|
|64|966.91|82.57|90.42|
|128|2991.43|157.95|146.44|

Shared residual and matrix arithmetic are the real performance improvement (~6.3×/11.7×/18.9× score kernel medians, ~1.23×/1.39×/1.58× end-to-end). Partition no consistent gain, stable sort easier to audit. Actual warm full-proof traced heap median compact→stable vector: 42,451→41,583 B at32;80,671→79,531 B at64;159,095→155,903 B at128. Proof wire allocation dominates; not a fixed RAM or compute superiority claim. Matrix estimated deep retained roster (both factors) ~92.6KB vs106.5KB at32,184.2KB vs212.5KB at64,367.6KB vs425.4KB at128; proof tuples necessary for byte-identical result. Current source training capability shared across all arms (unchanged Wave17); marker source freshly reverified every query. Strongest exact vector full scan same matrix/source proof, no unfair baseline. No GPU/native activity.

## Source changes and safety
Actual roster expansion via bounded ≤64-operation source transactions from size4 baseline; incremental descriptor source reads cumulative 64,128,256 for total two-factor roster (no duplicate source reads for unchanged rows), expansion wall ~100–178ms/118–153ms/309–395ms. Initial cold matrix directory issuance and fresh old compact bootstrap times recorded per world; source writes/verification dominate update. Actual duplicate descriptor insert at final size128, one-witness conflicting revision, then complete revoke yields exact current source refusal→unbounded competitor refusal→candidate restored, two local descriptor proof reads only (insert/revision; removal no read). Actual distinct 1e−12 near duplicate field remains different source proof, forces rank-boundary scalar refusal. Actual two-witness correction to partial 2/8 facets and complete required descriptor revoke refuse, no hidden competing identity. Managed same-CAS query roster add/revoke restores active roster and geometry but advances exact source epoch; old proof state no longer current, freshly verified query may preserve same candidate in new state. Training lineage sticky invalidation and same-CAS ABA checks remain Wave17; query roster outside-managed advance or replaced immutable block refused. 5/5 optimized tests. All source frames no factual or execution authority.

## Next
Avoid increasing search complexity further at N≤128. Biggest visible cost is repeated 19–77KB proof output: generation/owner/epoch/directory-bound immutable roster proof snapshot once per source state, then compact query-specific marker/candidate/competitor certificate referencing it, full recipient verification and fail closed stale/missing base/hidden competitor. Wave7–9 prior transport ideas can inform it; not implemented here.

## Reproduction
From experiment dir set `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1`, PYTHONPATH to Wave17 compact, Wave16 lineage, Wave14 expert, Wave11 factor access folders + checkout root, Wave13 adaptive helper sibling. `python bench18.py`, `python -O -m unittest -v test_matrix`. Each world evidence <180KB, includes actual source mutation receipts and exact score/identity/proof hashes. `aggregate.json` compact full summary; local `summary.json` just repeats per-world data and not published as separate large file. No remote writes by worker.
