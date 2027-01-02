# G70 — canonical bounded interval transport with current source proof
Coordinate packet = version/dimension (4 bytes), 4-bit precision per
facet, bit-packed codes, canonical zero padding. Decode reconstructs
closed admissible intervals, not a point. Source receipt binds canonical
query, chart/role/scope/time, identity, exact current frame digest/pins,
and precision packet. Cold receiver parses framing/coordinate payload,
ignores caller-authored provenance as authority, rereads actual source
and compares full canonical receipt bytes. Same-value revision blocks
old receipt despite identical coordinate packet; unrelated revision
does not. Missing source facets cannot be given positive precision.

Three seeds × four facet inventories × 12 observed candidates × four
precision levels = 576 exact issue/cold-receiver checks, 1,152 actual
HKB calls. Owner bytes unchanged. Four focused tests include malformed
padding/length, alias, forged provenance, cold clone, source revision,
revocation and missing facet. Full float32 reference uses identical
provenance metadata and numeric array, no extra array header.

| Facets / 2 bits per scalar | Coordinate wire | Raw FP32 values | Whole receipt | FP32 same provenance |
|---|---:|---:|---:|---:|
|2|7|24|898|915|
|9|16|108|907|999|
|24|34|288|926|1180|
|64|84|768|976|1660|

64 facets: 89.1% smaller numeric transport and 41.2% smaller whole receipt
than the same provenance FP32 byte reference. Precision loss is bounded
rather than exact point reconstruction; G69 provides independent quality
evidence. 64 facets are a chart size, not the native 64D entrance.
Source bytes/read count unchanged, average issue/verify ~3.8ms each at
64 facets; no claim of native effect, source authority without revalidation,
or actual network execution. Routing remains explicit and read-only.
