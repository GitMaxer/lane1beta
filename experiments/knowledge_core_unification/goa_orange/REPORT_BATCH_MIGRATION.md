# CSA40: atomic multi-context reported endpoint migration

**Scope:** numerical research component; no current HKB fact authority, graph
search, decoder or native integration. This is not a transaction that writes
to HKB. It applies a detached numerical patch after the caller has made an
explicit inventory of changed contexts. Any required malformed/unavailable
historical operand, current event ambiguity, within-group conflict, budget
exhaustion or insufficient final inventory refuses the entire batch. Existing
cross-group disagreement remains explicitly reported; no majority fact is
inferred.

## Algorithm

1. Validate prior capsule, stable actual group mapping and exact historical
   endpoint operands (group observation/source bindings and binary64 coordinate
   hash). Read each explicit changed endpoint once through the existing
   reported-only HKB read path. Reject event ambiguity or within-group
   conflicting values; an unavailable endpoint is not a verified absence.
2. Append newly observed actual group names together in sorted order; never
   recycle retired IDs. For every changed context compute differences between
   old/current admitted group sets plus their common-group receipt changes.
3. Union affected actors across changed contexts. Availability-changing actors
   require all old observed endpoint operands. Value-only changes outside those
   actors use the old exact local value-update mechanism. A value change for an
   actor already migrating is included in that single complete actor migration.
   Historical operands missing from retention may come from an actual raw
   materialized exemplar, an exact current unchanged individual group
   report in a changed endpoint, or a bounded current unchanged-context
   read matching the old receipt. No aggregate inversion; no guessing.
4. Subtract/add affected actors once from exact class or pair numerators,
   optionally choose CSA39 storage representation among explicitly available
   candidates, and produce a replacement capsule with updated complete receipt
   inventory. Existing storage and source evidence remain untouched. Validate
   the replacement capsule and owner journal stability. A batch that
   refuses never publishes a replacement proof. No authority is carried from
   retained numerical history to current pair serving.

All future reads still require fresh exact current endpoint receipts and
direct numeric parity, as CSA38/39. Unlisted changed contexts remain stale
until explicitly updated; independent pair results can still requalify.
The returned proof is not an executable or authenticated factual claim.

## Controlled real-source experiment

Reuses the pinned WISDM actor/activity and MHEALTH synchronous device-window
aggregation manifests from CSA36/39. Six directed fixture panels each,
with original held-independent, real measured descriptor provenance. The
experiments use FIT endpoint descriptors to author HKB fixtures, not a new
sensor study or ecological finding. All revisions below are **controlled
fixture changes**: a 5% shift toward a simplex centroid tests numerical
correction (not a new measured observation); new group labels explicitly
assigned by the fixture do not imply actor identity. Withheld actual
endpoints are admitted only under the frozen initial normalization.
Each panel tests three simultaneous scenarios on three contexts:
- overlapping withdrawal and relabel of one group, correction of that same
  group at a second endpoint, a different group's independent value correction,
  and a withdrawal at a third endpoint;
- controlled initial missingness, one withdrawal + correction + admission of
  a previously withheld exact report;
- a same-group conflicting value combined with other valid changes.

Three retention policies: retain old exact operands for affected actors,
retain only the changed contexts, retain nothing (actual stored exemplars
still available). Baselines: exact full current rebuild with stable
groups, direct complete current pair reads, and legacy per-context CSA39
sequential local patch on the already-final source body. The sequential
benchmark distinguishes patch-only read/time (optimistic reuse of its own
reads) and measured additional current retention rereads to prepare the next
patch; its legacy policy excludes within-group conflict reports rather than
atomically refusing. The full rebuild likewise admits only individually
complete reports; neither is a strict conflict-policy equivalent.
No held data is used for model selection.

## Results

108 attempts across 36 actual authored fixture batches. 53 accepted
(24 WISDM, 29 MHEALTH); 55 refused (36 deliberate strict within-group
conflicts; 19 missing historical operands). Every retained-actor and
changed-context-only nonconflict batch succeeded. No-retention WISDM always
refused; five MHEALTH admission batches succeeded using actual materialized
exemplar operands, not inferred hidden values.

- 2,396/2,396 resulting pair decisions matched the freshly rebuilt and
  direct current oracle, including binary64 displacement, actual groups,
  source pins and receipt/decision identifiers.
- 2,396/2,396 detached cold receiver decisions matched; 1,154 unaffected
  pair decisions retained exact parity after changes in other contexts.
- All 36 strict conflict attempts refused without an updated proof. The
  HKB archive remained byte-identical across every reader/patch attempt.
  The permissive legacy sequential and rebuild policies returned numerical
  candidates from remaining admitted reports; that is a different policy,
  not a false factual assertion or an equivalent strict atomic control.

Median component costs for retained affected actors (six panels each).
Time is wall-clock for local fixture work, subject to runtime variability
and competing experiments; all acquisition/serving costs are distinguished.

| Domain / batch | retained exact operands B | batch calls / raw reports | full rebuild calls / raw reports | batch ms | full ms | seq patch-only ms | seq + retention ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| WISDM overlap | 4728 | 3 / 68.5 | 12 / 281 | 120.0 | 92.3 | 151.1 | 167.2 |
| WISDM admission | 1379 | 3 / 49.5 | 12 / 201 | 82.3 | 167.8 | 227.7 | 254.1 |
| MHEALTH overlap | 2645 | 3 / 14 | 8 / 39 | 15.7 | 18.0 | 34.2 | 39.5 |
| MHEALTH admission | 827.5 | 3 / 11.5 | 8 / 28 | 16.7 | 15.1 | 39.3 | 43.3 |

The sequential patch-only control also used three current calls: batching
does not intrinsically reduce source calls against a perfectly reused
sequential reader. The actual extra retention reader used another three
calls; batch amortizes restoration, inventory processing, exact actor
migration and final capsule creation. WISDM overlap batch source bytes
51,930 vs full 212,918 (about 75.6% reduction); admission 37,547.5 vs
152,372.5 (75.4% reduction). MHEALTH corresponding 8,669.5 vs 24,103
(64.0% reduction), 7,100.5 vs 17,307.5 (59.0%). Retained old numerical
operands are charged separately. No extra reads were needed to acquire them
at initial atlas build.

Changed-context-only retention can erase the read advantage: WISDM overlap
12 calls/281 reports, MHEALTH overlap 8/39, same as full rebuild; WISDM
admission 8/137, MHEALTH admission 3/11.5. Retain relevant actor operands
only when justified by actual update workload. The adapter is not a
universal latency win: full rebuild was faster than retained batch on
median WISDM overlap and MHEALTH admission. The sequential baseline was
slower on all four median panels; conflict strict policy is not comparable.
Do not automatically prefer batch over full rebuild where reads are cheap,
affected context coverage high, or retained state costly.

## Reproduction and tests

Use pinned CSA36 external source shards (not committed) and the existing
GOA current reported-source integration package:

~~~sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_report_batch_migration --shards PATH_TO_WISDM_GOA_RELATION_ORIENTATION
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_report_batch_migration --shards PATH_TO_MHEALTH_GOA_RELATION_ORIENTATION
python -m unittest experiments.knowledge_core_unification.goa_orange.test_current_report_batch_migration -v
~~~

Compressed results preserve source manifests and measured costs. Nine focused
tests cover simultaneous availability/value changes with common actors,
current unchanged group exact reuse, bounded missing history, conflict or
event-identity rollback, new group and tombstone stability, canonical
context-order independence, no-retention refusal, foreign namespace,
duplicate inventory, insufficient final contexts, current requalification,
and unlisted stale endpoint isolation. Combined 245 tests passed before an
additional event-conflict regression; latest focused 9/9 passed.

No HKB write by adapter, native call, graph algorithm, autonomous new fact
acquisition or source authentication; future integration requires explicit
selection and evaluation against current architecture.
