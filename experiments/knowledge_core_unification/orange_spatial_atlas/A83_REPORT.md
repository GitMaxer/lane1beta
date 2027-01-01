# A83 | Typed C to existing Atlas envelope, HKB concordance, consumer references

Bridge the actual current-owner NTG1 chart to the existing AtlasEnvelope
role_bundle, real FP32 payload retaining exact interleaved complex
coordinates, factors (64,192,256), absolute typed layout sidecar and
derived source/chart/topology receipts. Verify both envelope and sidecar
against latest local owner; mixed/stale packets are refused. Generic
AtlasEnvelope.prefix_matches intentionally remains false when topology
pin changes, even when numeric prefix is exact; it cannot grant an old
layout's current qualification.

The HKB Query is independently supplied with exact digest and must
reference the same scope/context/source and entity, with uncertainty
false. No atlas coordinate is cast into HMCE's labelled cue64 or used to
construct HKB microfields. Real HKB Query parser and existing concordance
are exercised, using independent API fixtures (not actual native HMCE
readouts) paired with actual derived OEWN source charts.

ZAP and post-CA3 references are metadata-only, requiring explicit
role-bundle schema, source/chart/width and adapter identifier. This
branch has no ZAP implementation to call. The adapter identifier is
not evidence that a trained receiver exists. Actual post-CA3 trials
are separately A61/A71; **neither reference executes anything**.

Three fresh OEWN seed panels, 64 charts each:
* 576/576 exact current envelope and sidecar, 384/384 numeric prefixes,
  576/576 HKB fixture concordances and unchanged HKB packets.
* 1,152 metadata-only typed receiver references, all authority and
  execution false. 2,304 invalid HKB fixtures refused, 576 mismatched
  receiver widths refused, 576 stale packets, 384 mixed-sidecar refusals.
* Median dual wire 5,034 B at C512 (intentionally duplicated payload
  for compatibility). Median full fixture sequence 12.28–14.00 ms;
  not actual organism throughput. Compact nonduplicated export would
  require a separately agreed interface, not an implicit cast.

This is an experimental independent geometry boundary, not deployed HKB,
ZAP, or neural integration. No runtime files changed.
Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_nested_typed_bridge --xml /path/to/english-wordnet-2025.xml.gz.
Source https://en-word.net/static/english-wordnet-2025.xml.gz
(CC BY 4.0 + WordNet license), pinned SHA-256.
