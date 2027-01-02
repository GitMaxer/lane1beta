# G74 — exact current-source intrinsic triangle packet
Canonical two-bit child paths, uniform depth has fixed 5-byte header,
nonuniform depths use packed five-bit metadata. Strict version/size/
padding/depth, no alternate uniform representation. Receipts bind
exact current source scope/role/query/identity/frame and path packet;
cold receiver reissues from actual frame, ignores caller metadata as
authority. Same-value revision, altered valid cell, unknown positive
depth and tampered metadata refuse. Current source owner unchanged.

Three seeds × three chart sizes ×12 candidates × three equal-bit
budgets =324 exact issue/cold checks per arm, 648 actual HKB calls.
At box 2 bits/scalar vs triangle depth3 (6 bits/facet):

| Facets | Box→triangle coordinate bytes | Whole receipt bytes | CPU per issue+cold |
|---|---:|---:|---:|
|9|16→12|907→902|3.85→4.19 ms|
|24|34→23|926→914|5.02→6.03 ms|
|64|84→53|976→944|10.03→12.56 ms|

64 facets: 36.9% smaller coordinate wire but only 3.3% whole receipt
reduction; provenance dominates. Higher depth12 64-facet CPU
9.60→26.42ms, a genuine regression in scalar encoding. Exact source
bytes/read count same as G70. G73 separate held results establish
geometry advantage at equal coordinate bits, not time or native
advantage in this transport. Optimize codec before default.
