# Y167 packed-only source correction records, actual storage measurement
72/72 actual Y143 source correction records from two independent
qualified archives. Y161's source-only codec decision reused,
numeric decoded value parity all72. Unlike the same-owner Y163
comparator, bank retains no original FP32 correction vector.
Original byte digest verified on exact fallback; all15 actual
numerically zero rows contained IEEE signed zeros, so use a
65-byte sign mask (516 bits), not an implicit positive-zero
vector. All15 reproduce original correction bytes exactly.
For nonzero rows retain codec, payload and uncertainty; exact
flag is checked against original digest, not a held target.
Source binding hashes used here are fixture identities, not
native authorization. Runtime native FactPermit still required.

| Seed | Raw payload | Packed-only payload incl signed-zero masks | Raw retained Python B | Packed retained Python B |
|---|---:|---:|---:|---:|
|3803|74304|17295|82744|39819|
|3809|74304|14014|82744|34590|

Retained Python allocations−51.9%/−58.2% (tracemalloc delta
after GC, external common binding objects excluded); payload
−76.7%/−81.1%; construction peak 84913→56549/51544 B.
Measured isolated bank storage, not process RSS or organism
memory. Raw baseline stores original bytes, binding, digest;
packed bank includes all retained record/codec/payload, scope
and digest metadata. Four focused tests verify signed-zero
byte exactness, corruption, stale/wrong/foreign owner, thread/task,
closed cache and capacity. No new native output or activation.
