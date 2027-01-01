# Y181 canonical portable binary snapshot, actual measured whole record bytes
Two qualified actual Y143 source banks / Y161 chosen codec
records, 72 sources total; V1 canonical bounded little-endian
binary header and immutable payload. Trusted snapshot digest,
current exact source Binding list, same W raw digest and
source registry epochs required before rebinding to live owner;
no executable pickle and no serialization of live owner or
authority. Reserved-zero bits and scale/error canonical forms,
bounded expected list consumption, exact original signed
zeros and source/record seal validation. Five focused tests
including corrupted and rehashed malformed input, wrong scope,
foreign execution, stale epoch and bounded expected inventory.

| Seed | All-FP32 same-record snapshot | Packed snapshot (all metadata) | Packed payload | Median restore |
|---|---:|---:|---:|---:|
|3803|81716 B|24379 B|17295 B|2.969 ms|
|3809|81716 B|21090 B|14014 B|2.009 ms|

Whole file bytes −70.2%/−74.2%, not only payload.
All72 actual record bytes/hash/error/exactness preserved,
canonical freeze after restore byte-for-byte; restored bank
full 72 actual CPU score/read digests equal Y178, per-rival
certification and one projection each. No native persistence
or whole-model memory claim, no default/main/shared.
