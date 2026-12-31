# P123 — persistent candidate sidecar, one fact owner, batched invalidation

P115 exact structural invariant candidate was attached to existing HKB
source receipts but had no persistent binding envelope and used a
detached full copy of ExperienceCore on each refresh, then one immutable
Atlas reconstruction per revoked source. Test a read-only sidecar:
canonical checksum snapshot of invariant atlas + exact historical receipt
bindings + owner namespace/scope + source journal prefix hash.
Validate historical source pin, scope/context, and exact journal ancestry
against the existing ExperienceCore. Same content lineage can be copied;
digest integrity is not authentication. No duplicate fact journal,
no new writer, no runtime. Current read remains pinned to exact owner
generation; any unrelated or related owner change requires explicit refresh.

Optimize via private read-only cached owner state (not exposed), scan
historical receipts and current active pins once, batch revoked raw source
SHA into one immutable InvariantAtlas construction. Compare against
P115 sequential refresh exactly, including all historical cell IDs,
records, revoked set, per-cell candidate output. Revalidate snapshot
restore after unrelated append, revision, mass revoke, contradictory
source and divergent owner history; reject forged pin/checksum, no
resurrection of a revoked group via candidate sidecar.

Actual Flat CPU input-only seeds 10397/10403. Two cohort sizes 12 and
48 exact structural cells, 4 distinct raw source groups each, fit/cal
support 2+2. Use actual BPE span view from P115; deliberately revoke
one fit source per cell for half of cells and add unrelated observed
source(s), and then cold restore; check all routes and compare median
refresh wall time on same owner over 3 iterations. Reference P115
and optimized byte-equivalence must be 100%, all wrong/foreign scope
refused. Report timings measured in CPU cloud, not full runtime
acceleration. Gate equivalent current outputs, exact persisted lineage,
no fact authority; speed claim only if both cohort sizes/seed robust.
