# G35 – batch-local strict numerical reconstruction reuse

G34 reads the exact current support union once. Within that bounded
call only, reuse the numerical reconstruction check by namespace,
full map digest and both exact support digests, **after** matching
current support on every individual request. This shares neither source
authority nor a fact, nor any read across calls. A negative numerical
check grants nothing; stale support never enters the numerical cache.
Explicit disabling preserves original G34 comparison.

18 controlled actual HKB panels, 432/432 exact result rows with
identical HKB calls/inspections and per-map lineage. Same map requests
18→6 reconstructions, median1.17×. Six requests36→18 reconstructions,
median0.98×. Distinct maps18→18, median1.17× is timing noise rather
than an algorithmic gain. No universal acceleration. Test spies
confirm each new call starts clean and a revoked support does not
trigger reconstruction. Scope and authority unchanged.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange.benchmark_cross_space_numerical_reuse
