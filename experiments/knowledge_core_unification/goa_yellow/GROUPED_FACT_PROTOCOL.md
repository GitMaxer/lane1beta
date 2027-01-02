# GOA-YELLOW · exact grouped current-HKB compatibility masks

Locked before implementation/evaluation. Root _pair/FactGraph/classifier
and all prior builders untouched.

## Mathematical equivalence

Within a pinned current scope and canonical bounded ID inventory, positive
relation iff same proposition OR same-source shared subject OR same-source
typed join in either direction, except hard functional conflict overrides
all compatibility. Define bitmask groups:
P(subject,role,object) exact proposition, F(subject,role) functional slot,
S(source,subject) shared subject, I(source,object,target_type) incoming,
O(source,subject,domain_type) outgoing. For row i, forbidden = F_i \ P_i
(or empty for nonfunctional); positive = (P_i ∪ S_i ∪ O[source,obj,target]
∪ I[source,subject,domain]) \ forbidden \ self. This is equivalent to
root _pair precedence on every unordered pair (same proposition before
functional conflict, typed join before shared subject, unknown otherwise).
No guessed compatibility, no missing-conflict default. Exact unknown is
complement of positive/forbidden/self over the supplied current inventory.

Read only bounded current records plus their role/domain/target metadata;
scope+generation pin before/after, reject foreign/stale/ill-typed/
duplicate IDs. Local dictionary bitmask groups; no global HKB copy
and no O(n²) materialized pair receipts. Compact certificate stores
canonical IDs, scope/owner/version pins and group masks (proposition,
functional slot, same-source subject, typed incoming/outgoing matched
pairs). No independent fact store. Owner pin is caller/view provenance
not inferred from Map. Public qualified-view entrypoint revalidates
complete current slot closure with verify_current_view; low-level
current-key API only guarantees exact pair classification on supplied
inventory, not query closure. On-demand pair explanation resolves two
current records, checks owner/version/scope and exact graph membership,
reproduces precedence independently, refuses stale/tampered mismatch.
It is a structural explanation, not a new HKB fact or fabricated receipt.

Charge record/role/type lookups, bucket/bitset updates, sort/materialization,
mask extraction and certificate assembly using explicit deterministic
scalar/graph-width-word schedule before execution. Constructor uses qualified
cost-aware validating original/transpose selector on generated masks,
charge actual remaining budget. No graph/certificate on cutoff/refusal.
Compact independent verifier reads current inventory again, groups via
sorted tag partitions (not production dictionary grouping), verifies all
certificate memberships, reconstructs positive/hard-conflict masks from
groups with separate method, checks graph rows and pins. Audit separately
metered; full independent old _pair pairwise oracle also used for all
test and scaling outputs. Query-view verification separate declared
work, never hidden. No factual or native promotion.

## Validation

Exhaustive small authored actual HKB Map combinations (duplicate
observations, same source shared subject, typed joins, self loop,
functional conflicts overriding shared subject/join, cross-source unknown,
typed/context boundary); random small actual maps; full parity vs
root _pair for every pair including exact explanation status. Tamper
groups/masks/owner/generation/context/foreign IDs/duplicate keys, stale
revision, malformed type adapter, incomplete/forged view, budget exact/
one-less and zero cutoff. Verify no global records enumeration by guarded
lookup-only adapter. Current HKB version unchanged. Test compact verifier
independently and explicit incomplete refusal. Prior suites unchanged.

## Fresh scaling on pinned actual HKB Map

Seeds 9101,9103,9107; n=8,16,32,64,128,256,512;
families sparse cross-source distinct subjects, dense same-source common
subject nonfunctional, forbidden-heavy single functional slot distinct
object values, typed chain/join/duplicate with multiple sources,
mixed typed roles/contexts with conflicting coobserved and duplicate
facts. Each actual immutable Map built from authored fixture; only C
current IDs requested, other-context observations excluded. Permute
requested ID order (canonical graph order fixed). Independently compare
full positive/forbidden masks and pair explanation samples against root
current classify_fact_pairs/_pair over all actual classified pairs.
Same constructor selector on old explicit pairs vs new direct masks;
report old declared record+pair work and constructor, new grouped
work and constructor, compact verifier separately and grouped+verifier,
group inventory/certificate masks vs old pair receipt count. Work meter
is declared operation accounting, not CPU instruction count, native ATP,
or truth completeness. Old pair classification granularity differs
from grouped scalar/word scheme; state distinction explicitly. Observational
wall timings separate, no claim of native speech. All cases retained,
no post-hoc family tuning. Primary qualification exact mask parity on
all actual fixtures, no false present/unknown/conflict, budget safe;
efficiency separate, report regressions/small shapes.
