# A81 | Pure nested typed geometry value and cold source verification

A79 establishes numeric prefixes but does not define a standalone value
that can be received without either a candidate search or a point
codebook. A81 implements the independent derived geometry type in
nested_typed_geometry.py. The current TypedWitness (canonical observed
role/endpoint pairs and external archive digest) is supplied separately;
the NTG1 packet contains only bounded identity/source epoch/pin,
counter seed, numeric chart spans and finite complex64 payload.
No source endpoint IDs are presented as readout answers. A packet or its
hash does not authenticate external facts, and authority is always false.

* Create an equal64 base; expand only at acknowledged 256/512 width
  transitions, allocating sqrt-degree new spans without rewriting old
  coordinates. A genuinely new source-observed relation may activate
  in an extension only, not silently take a prior factor's coordinates.
* Revise exactly one allocated role against prior and next witnesses.
  A fully deleted role keeps zero-valued tombstone spans. Re-add requires
  a next explicit observation epoch. Old source generation, foreign
  identity, changed unrelated source, and forged numeric payload refuse.
* Canonical wire validates schema, finite values, full nonoverlapping
  layout and exact current derived bytes. Prefix projection is purely
  numeric, not a fully qualified atlas when new roles exist only in
  extensions. Current external witness must be supplied by an owner;
  a matching old chart plus old witness by itself does not prove live
  currentness. A82 addresses local latest-owner lifecycle.

Actual OEWN 2025 observations: three fresh seeds, 64 charts each from
6,973 eligible source entities with 3–24 observed relation types. The
staged role arrival/removal/restore mutates visibility in a benchmark
using actual recorded edges, not real alterations to OEWN. All counts:

* 192/192 base and 192/192 extension byte prefixes exact; 192/192
  fixed-width new-role activations refused.
* 192/192 deletions to zero tombstone and restoration exact; 64,482
  real coordinates of unrelated roles protected bitwise.
* 576 stale witness requests and 192 forged payloads refused.
* 192/192 cold independent process verifications, no eager codebook
  or previous original object; exact geometry pins reconstructed.
* Median C512 wire 2,354 B (raw numeric 2,048 B), local sequence
  2.08–2.33 ms, cold process per 64 records 1.22–1.65 s.
  These are component timings, not native throughput.

Four distinct items remain separate: actual source evidence, source
authorization by caller/owner, geometric representation, and reader.
No production or ZAP/HKB/native execution path enabled. Unit tests cover
prefix, local/tombstone repair, foreign source, noncanonical wire and
tampered payload verification.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_nested_typed_lifecycle --xml /path/to/english-wordnet-2025.xml.gz.
Source https://en-word.net/static/english-wordnet-2025.xml.gz,
pinned SHA-256 (CC BY 4.0 + WordNet license).
