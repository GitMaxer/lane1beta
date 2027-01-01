# Y147 bounded immutable packed correction storage
Isolated reusable PackedBank, immutable typed per-source payload and
hash including source binding, codec, scale, error metadata and payload.
Checks exact row/source/fact binding, owner object identity, projector
revision/epoch, thread, bounded row count and payload bytes. Failure
returns no cache lookup; corrupt payload fails validation. Close drops
stored payload references. It intentionally does not issue native fact
authority: caller must validate actual current source/row/query permit.
Stored row and fact binding in actual archive check derive from the
original trained source receipt, not a live fact permission.

Three focused tests PASS: exact signed int4/int8 and float codec bytes,
roundtrip error metadata, stale/foreign/missing scope, duplicate/budget,
integrity failure. Independent actual archived native donor checks
36/36 selected codecs, payload SHA, error and decoded FP32 bytes on
each 3803 and3809; all 72 exact compared to Y146, same payload
17,964/17,194 B. No dense original correction retained in cache unless
that row selected FP32. Byte count includes delta scale/error metadata,
not Python wrapper/provenance or whole owner memory. No native read
admitted, no score or output override, no default/main/shared.
