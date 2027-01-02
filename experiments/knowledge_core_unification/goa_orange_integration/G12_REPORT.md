# G12 — Exact scoped multi-query atlas batches

G04 batches a common candidate set; G11 actual effect-bound geometry can query distinct local candidate scopes for different contexts. `rank_atlas_batch` now accepts explicitly supplied per-query candidate sets and the exact caller-provided union. It qualifies/projects the union once and evaluates each query's precise subset (including its own unknown / filter refusal). Neither graph search nor expansion. Missing candidates in one scope never contaminate another; undeclared/duplicate/incomplete union refuses. Witnessed metric re-reads all selected FIT/CAL source receipts once per scoped batch. Query-specific context shares, candidate order, numeric score, source and role lineage are unchanged. No authority cache across calls.

Actual HKB KnowledgeBody.read/Frame API on six independent controlled effect worlds, strong baseline already groups by shared context rather than scalar query. Two separately qualified context batches vs one scoped union batch, 144 queries, **1,728/1,728 exact ranked rows and 72/72 exact scoped refusals**; HKB calls **4,272 → 2,136 (2×)**, median elapsed CPU 1.63× faster. Same outcomes, map, model, observed geometry, and query-specific candidates including one explicit missing candidate in the first context. Compact transport 1,153,599 → 712,755 B (38.2% smaller) because common lineage represented once. Three tests cover exact scopes, filter/refusal ordering, and invalid unions. Actual HKB API synthetic fixture: no factual write, native or external semantic implication.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange_integration.test_scoped_atlas -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_scoped_atlas
```
