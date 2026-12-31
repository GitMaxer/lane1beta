# M132 — prepared authority for discovered physical domain receipts
M128 full verify hashes the complete source inventory on every
candidate. Here a trusted process-owned authority validates the
immutable current snapshot on install/update, caches exact physical
field+proof and uses the authoritative generation pin. Query still
recomputes actual pair geometry and source-candidate seal, blocks
stale generation and geometry retirement. Not arbitrary-Python
tamper resistance or cryptographic external-source authentication.

Three real WISDM panels, 972 candidate queries including within-source
mismatched controls: **972/972** exact canonical parity; 366 accepted
(positive+negative combined). 366/366 field resolves exact; after
actual support revocation 366/366 stale rejected and current
canonical candidate parity. Median admit full/prepared
265.7×/155.9×/105.1×; resolve 79.6×/53.8×/49.2×.
Component CPU timings exclude lifecycle preparation, not organism
speed/energy. Admission mistakes inherited from M128 unchanged.
`M132_PREPARED_DOMAIN_RESULTS.json`; [WISDM](https://doi.org/10.24432/C5HK59).
