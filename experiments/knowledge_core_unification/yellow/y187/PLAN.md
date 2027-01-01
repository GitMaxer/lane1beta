# Y187 immutable compact packed snapshot-backed source store
Y181/Y182 canonical trusted V2 bytes already include all source
and codec metadata. Y186 synthetic identity scale shows Python
Record/Binding object overhead. Build read-only compact bank
holding just validated immutable V2 binary blob + sorted uint32
row/offset arrays; verify each original Record once at open
using full trusted digest/current expected Binding inventory,
then release all Python per-row Record objects. Direct bounded
lookup via row index and exact source/current feature/fact
digest, decode immutable raw payload as view or integer
unpack; no per-query re-hash of immutable data. Owner,
revision, epoch, thread/task and live native FactPermit
separate. No mutable mmap/zero-copy untrusted file.
CPU score lease accepts exact CompactBank type (not arbitrary
provider); test same actual Y143/178 72 complete score hashes
and source/zero exact bytes, all malformed/stale/foreign gates.
Synthetic scale using actual value distribution, compare retained
blob+index metadata and lookup/build cost, no native scale
claim. Explicit compact store, original default bank unchanged,
no native hooks/main/shared.
