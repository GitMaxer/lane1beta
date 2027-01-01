# A82 | Latest-source owner and role-local requalification

A81 matches a specific supplied witness. A82 adds a process-local owner
that records latest witness and derived chart, serializes modifications by
a reentrant lock, and checks exact compare-and-swap lease. A local
HMAC binds role receipts to this owner and exact observed support,
role-version, spatial spans and numeric bytes. It does **not** make
external observations true. No candidate-ranking algorithm or native
execution interface is added.

An unchanged role may explicitly refresh its prior receipt at the
latest chart generation, including a wider prefix, only if support and
all prior bytes still match. A role-local version changes on any support
change, including removal and later restoration of the same bytes,
or archive provenance change. Thus deletion then restoration cannot
resurrect an old receipt. Fresh current qualification is separate.
Chart retirement tombstones the identity. Source auth remains outside.

Three fresh OEWN seed panels, 128 source entities each, using real recorded
roles and staged visibility changes (not actual source edits):
* 384 charts, 768/768 64→256→512 numeric prefixes exact.
* 1,536/1,536 successful unchanged-role expansion requalifications,
  768/768 protected-role requalifications during revision and restore.
* 384/384 local complete deletion/restores exact, 129,988 unrelated
  real coordinates protected bitwise.
* 1,152 changed-role (including resurrected old receipt) refusals,
  1,152 stale lease refusals, 768 forged receipt refusals, 768 retired
  identity/lease refusals; 384/384 exact current wire verifies.
* Median sequence 3.37–3.47 ms (includes registration, two extensions,
  receipt issuance/refresh, deletion/restore, checks, retirement). This
  is not a full organism or hardware measurement.

Unit tests include real concurrent two-writer compare-and-swap (only
one winner), archive provenance invalidation, old-packet refusal,
source role retirement and attempted receipt forgery. No owner state
is serialized as portable authority. A81's cold packet remains a
derived value which requires a separately supplied current witness and
new owner registration/qualification after process loss.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_nested_typed_owner --xml /path/to/english-wordnet-2025.xml.gz.
Source https://en-word.net/static/english-wordnet-2025.xml.gz
(CC BY 4.0 + WordNet license), pinned SHA-256.
