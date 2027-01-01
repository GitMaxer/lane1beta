# A99 | Unified independent spatial packet and current observation owner

Existing A83 role-specific bridge leaves continuous charts separate.
A99 implements one strict readout-neutral SpatialPacket (SPA1) with
kind, width, source/epoch/chart pin, canonical FP32 payload, checksum,
explicit authority=false and execution_permitted=false. Types:
typed_role_bundle, learned_phase_point, spherical_mixture. The packet
does not encode per-role spans or model weights; these remain separately
held by the chart owner. The new ContinuousAtlasOwner supplies current
process-local lease, checks actual witness and geometry, rejects stale
or retired identities; spherical extension/revision and learned
phase revision are explicit. A rotated candidate cannot become a
source packet by passing its shape. No direct mapping to HMCE cue64.

Actual observed OEWN/HAPT/WISDM source geometries, three fresh panels
(24 examples per type per panel). Independent HKB Query serialization
fixtures use real Query parser and explicit matching symbolic entity,
source and context; **not native HKB learning or native cues**. ZAP
and post-CA3 references inspect declared schema only; no receiver
execution or claim of adapter validation.

* 504/504 exact current packets and 504 unchanged independent query
  confirmations, 1008 metadata-only consumer references.
* 504 uncertain HKB fixtures, 288 stale packets, 18 cross-type packets
  and 72 rotated derived candidates refused.
* 144/144 numeric prefixes exact across types supporting extension.
* Example packet bytes: typed C256 1399, learned C64 642, spherical
  C256 1398–1399, avoids duplicate chart payload. Chart and witness
  separately required, not included in this measurement.
* All three source type fixtures verified; no actual HKB, ZAP or
  post-CA3 integration. No runtime files changed.

Process-local owner is not persistent external source authority. The
packet is a transport of exact current geometry, not an instruction to
read, execute or infer facts. Detached compatibility boundary only.
Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_spatial_geometry_bridge --xml /path/to/english-wordnet-2025.xml.gz --hapt /path/to/uci341.zip --wisdm /path/to/wisdm.
Actual source archive pins in A99_RESULTS.json.
