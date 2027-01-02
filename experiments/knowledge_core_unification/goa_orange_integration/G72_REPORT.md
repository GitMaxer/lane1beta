# G72 — source-current shared progressive transcript
Issue and verify each explicit prefix against one actual current typed
HKB frame per transaction. Same individual G70 receipts and bindings,
with provenance shared once in a canonical ordered transcript. Cold
receiver ignores caller provenance, reconstructs all prefix packets
against one fresh actual frame. Same-value revision invalidates old
transcript, alias/cold clone equal, tamper, nonnested, trailing bytes
and positive precision on missing facet fail closed. No persistent
lease or concurrent-write claim.

Three seed owners per facet inventory (9/24/64), 12 candidates, 2/4/8
prefixes = 324 exact issue+cold transcript checks, 1,512 constituent
prefix checks. Separate issue+cold would read 3,024 source frames;
shared read 648, identical source proof and coordinates.

| Facets / 8 prefixes | Repeated receipt bytes | Shared transcript bytes | Repeated→shared source calls | CPU per candidate |
|---|---:|---:|---:|---:|
|9|7325|1579|16→2|28.7→14.1ms|
|24|7588|1835|16→2|51.8→27.6ms|
|64|8288|2535|16→2|62.1→43.4ms|

At 64 facets/8 prefixes: 69.4% less whole transport, exact same packets,
source byte traffic 120.7k→15.1k (8×), CPU 1.43×. This is measured
against repeated fresh prefix source issuance/revalidation, not against
a single full HKB retrieval. Single transaction must be serialized
against writers; no native, network throughput or semantic claim.
