# A45 · Typed Atlas envelope and actual HKB query boundary

Wire v1: explicit kind, candidate/derived/observed-geometry state (not
source truth), scope/context/opaque ID, source epoch/pin, chart and base
chart pin, topology pin, factor layout, precision, 64/256/512 payload.
Strict canonical JSON header + exact binary FP32 or FP64 + checksum,
duplicate/unknown fields and nonfinite/invalid shape refused. Prefix
matching checks factor layout, source, topology, precision and bytes,
not a semantic or identity match. Independent current source pin checked.
Actual HKB Query.parse imported, direct same-scope/context/provenance
check against independently supplied query bytes; returns only
separate_geometry_only. Existing HKB cue64 comprises labelled HMCE
channels, never filled by casting Atlas C64. No new native write,
post-CA3 code or execution authority. 2/2 focused unit tests.
