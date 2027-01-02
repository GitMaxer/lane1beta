# G34 – multi-map same-atlas exact current read batching

Refactor single ranked strict projection into explicit request plan and
private exact current read processing; no change to standard authority
logic. New bounded same-atlas explicit batch coalesces only identical
canonical HKB packets within the one caller-serialized read. Per-map
regions reconstructed with their exact support/requested subset, exact
rank/FIT/CAL map reconstruction and source guard remain unchanged. Actual
counters at batch level; serial-equivalent calls separately recorded.
Shared source reads are not independent witnesses, no new authority,
cross-call cache or graph search. Revoking shared support invalidates
dependent maps only.

18 actual controlled HKB panels.432/432 exact result rows, typed source
and geometry parity vs separate strict calls (per-result counters not
repeated). Same map overlapping requests:1,188→432 actual calls (2.75×),
median1.20×. Distinct maps sharing target support:1,188→990 calls,
median1.06×. Six requested maps (repeated support):2,376→1,008 calls,
median0.98×. Thus call reduction is real, CPU not universally improved;
repeated numerical map refit remains cost. Strong next step is within-call
exact numerical reconstruction reuse, not skipping source reads.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange.benchmark_cross_space_many
