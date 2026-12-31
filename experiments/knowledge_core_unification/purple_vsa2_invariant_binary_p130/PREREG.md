# P130 — lossless float-block packing for persistent invariant sidecar

P123 persistent sidecar costs ~163 KB/48 exact cells. Optimize only
derived sidecar storage, not original HKB or source history. Compare
strong generic zlib9 of exact canonical P123 snapshot vs separating
64D numeric cells into little-endian float64 binary with metadata
JSON then the same zlib9. No precision reduction, no hashing away
coordinates, no omission of source pins, exact original snapshot SHA.
Bounded decompression, exact size, metadata and digest, no trailing
bytes; use original P123 restore to validate source ancestry.

Two fresh Flat CPU seeds 10467/10469, actual P123 fixture 12/48 cells,
48/192 independent source receipts (repeated support same exact
coordinates), zero physical ticks. Exact original canonical snapshot
bytes, cold restore, source revocation and stale checks against
uncompressed; corruption and truncated/overlong streams refused.
Median 20 bounded encode/decode timings: compact candidate needs
>=10% smaller than generic zlib9 at both sizes/every seed and
decode <=2x generic. Report cold parse, no runtime compression claim.
