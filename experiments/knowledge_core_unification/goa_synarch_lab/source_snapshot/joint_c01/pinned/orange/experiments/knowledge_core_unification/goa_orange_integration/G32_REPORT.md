# G32 – candidate-scoped context product

Accept explicit per-query candidate sets and exact supplied union. Each
positive-share factor qualifies only the union required by its active query
rows, never expands or discovers candidates. Preserve current source checks
and refusal/source lineage; zero-share factor not read. No Yellow search.
Tests reject inconsistent union and prove exact parity with separate
scope-limited reads.

Six actual HKB controlled fixture panels, two distinct chart widths,
48 possible candidates, six queries with 12 explicit candidates each:
432/432 exact result rows. Actual HKB calls6,336→1,584 vs serial
(4×), same batch calls as eager full union1,584; factor rows576 vs1904
(−69.75%), median CPU3.38× vs serial and1.24× vs eager. No universal
quality/latency claim. Full map qualification remains current; no source
read cache, inferred facts or native execution.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_scoped_context_product
