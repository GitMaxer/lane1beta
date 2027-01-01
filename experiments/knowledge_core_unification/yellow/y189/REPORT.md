# Y189 incremental verification of compact snapshot opening
Same canonical trusted V1/V2 format and current expected
Binding inventory, exactly same per-record validation, no
partial compact publication if a late record is malformed.
Streaming scan yields one Record and validated cumulative
payload only; compact opens construct immutable row directory
and immediately discard each Record, not a full temporary Bank.
Regular restore still canonical; 15 earlier package tests and
one late-duplicate-record failure test PASS. Two actual native
source banks,72/72 exact full packed read/score digests after
streaming compact open (Y187/Y178 previous proofs). No runtime
hook or native scale claim.

| Synthetic rows | Materialized open peak incl blob | Streaming peak incl blob | Materialized/streaming median open ms |
|---:|---:|---:|---:|
|2048|4,095,830 B|1,344,902 B|184.79/115.40|
|16384|32,745,660 B|10,323,983 B|1430.87/927.07|
|32768|65,769,883 B|21,506,985 B|3075.56/1827.96|

At32k −67.30% peak and 1.68× verified opening; retained
blob+index remains18.885MB. Three alternating measured
old-materializing versus streaming opens per synthetic size;
unique sampled lookups same exact payload bytes and flags
(1757/3587/3847). Both require trusted external digest and
live binding inventory. Retained metadata overhead unchanged;
expected external inventory and immutable blob preprovided,
blob size included in peak. No whole organism memory/time,
no native query authority or default/main/shared.
