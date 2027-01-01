# Y206 portable explicit transition-grid calibration candidate
Extracted separate opt-in source-only function using existing qualified
SourcePair, bounded CPU FP32 W, full original vocab and original scalar
calibration. Additional fixed transition-only and transition+rate
directions, material source improvement >1e-4; represented FP32 source
margin checked against original. Direct tiled source margins avoid
unstable threshold approximations, original ties retained. Same existing
source-only codec, immutable Bank, storage binding, owner/epoch and W
revision; no native authority grant. Reject malformed/foreign/stale
projector before hashing. No changes to original scalar default.

All72 actual previously measured Y204 source coefficient vectors, chosen
families, correction bytes/digests, source margins and codec choices exact.
All72 actual fixed wrapper portable packed first winners reproduce,
payload18,168/14,576B, score/read SHA recorded; a repeated full archive
verification after validation hardening is byte-for-byte identical.
Four focused tests PASS, standalone import outside checkout with only
portable paths (no Ziwago/experiments imports).

The new candidate is a tested source calibration implementation, not a
native active loop/FactPermit, complete speech or source truth. Native
same-owner experiment below must precede activation.
