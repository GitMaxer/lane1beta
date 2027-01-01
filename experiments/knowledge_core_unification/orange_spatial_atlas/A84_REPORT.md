# A84 | Prepared immutable typed owner: exact checks without global rebuilding

A82 strict owner rederives a full chart for every read/revision. A84
introduces a separate experimental PreparedTypedOwner. It retains the
strict owner unchanged. For an internally generated immutable current
chart/witness pair, cached lease and canonical wire are exact current
values; latest-lease checking and packet equality need no rederivation.
A single-role revision checks exact source transition and unchanged
observations, recalculates only changed relation spans, verifies unrelated
bytes, constructs the next immutable current chart and updates receipt
versions. Extension still uses the strict verified implementation.

This relies on the in-process immutable owner invariant after verified
registration, not on accepting arbitrary received payloads; a prepared
receiver checks exact current wire, not foreign authority. Recomputed
external verification remains available. No production changes.

Three fresh OEWN seed panels, 128 source entities each, actual observed
roles with staged deletion/restoration, strict and prepared versions
on identical sequences. Alternating timing order:
* 3,072/3,072 exact warm read and 3,072/3,072 exact packet verifications
  per method. 1,536/1,536 full post-revision wire parity and independent
  strict rebuild of every prepared revision.
* 3,072 stale and 3,072 wrong-wire refusals across both owners;
  3,072 unchanged-role receipt refreshes exact. No cached chart
  remains after retirement.

| Component | strict median range | prepared median range | paired median speedup |
|---|---:|---:|---:|
| read |191.0–194.1 µs|1.78–1.88 µs|103.1–107.4×|
| verify packet |232.5–236.7 µs|5.57–5.72 µs|41.4–41.8×|
| local revision |559.7–569.5 µs|94.2–96.4 µs|5.86–5.97×|

Prepared owner caches an extra median 2,362 B canonical wire per
live C512 chart plus Python metadata; latency gains are component
microbenchmarks, not whole-organism acceleration or resource parity.
The strict owner remains the reference and default. Prepared owner
does not bypass native integrity gates, and no new bridge or runtime
activation is implied.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_prepared_typed_owner --xml /path/to/english-wordnet-2025.xml.gz.
Source https://en-word.net/static/english-wordnet-2025.xml.gz,
pinned SHA-256 (CC BY 4.0 + WordNet license).
