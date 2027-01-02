# G57 — exact batch-local immutable parse and current-frame metadata union

G56 shares actual canonical HKB Frames within one serialized call, but
repeats exact canonical parse, digest and actual frame-wire serialization
across the explicit logical plans. Optional prepared union engine may
share only pure raw-byte→canonical Query parse and canonical packet SHA
before reads, plus exact actual current Frame wire SHA and bytes length
after its first actual read, typed directional role derived from that
same canonical packet. Each plan independently verifies expected
anchor/identity, role, scope/context/time, actual frame status and source
provenance, still constructs its own recipe, result and logical read
order. No external injectable cache or cross-call cache. Aggregate raw,
scope, logical and canonical caps and all-plan preflight before source
read unchanged. Batch metadata bytes tracked separately (not RSS).

Paired reference G56 batch vs opt-in prepared union for 3 fresh controlled
HKB seeds, 8/32 candidate anchors and query counts1/4/8/16. Same explicit
plans, fixed full union and best-first lazy separately, 2 repeats alternate
order. Bitwise identical batch output objects and source read counts,
receipt/digest/lineage, same query and candidate geometry. Independent
tests actual scope/time/reverse identity, same-canonical wrong expectation
local, source CAS same-value revision changes affected frame only, invalid
later plan no source I/O, no cross-call parse/source proof lease. Report
CPU speed, actual source calls, logical metadata records, extra memory
proxy; reference remains default unless later reviewed. No source truth,
graph or native authority claim.
