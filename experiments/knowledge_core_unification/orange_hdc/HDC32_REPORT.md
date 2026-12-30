# HDC32 result — redundant hard locations are not a free capacity gain

Complete 4 fresh seeds × 3 loads × 6 noise combinations × 32 probes × 7 modes = 16,128 decisions. All returned pointers checked against an independent revision commitment. No incorrect pointer released. The numbers below are correct recoveries out of 128 per condition, not native speech or DHT results.

| Load | Address flip | Binding flip | Exact locator | SDM1 | SDM3 | SDM5 |
|---:|---:|---:|---:|---:|---:|---:|
|256|0|0|128|127|123|95|
|256|.10|0|128|72|89|70|
|256|.25|.10|125|36|55|39|
|512|0|0|119|117|88|45|
|512|.10|.10|102|40|29|17|
|1024|0|0|68|77|46|22|
|1024|.25|.10|46|18|7|8|

Each mode uses 32,768 bytes of logical int32 counters. SDM3/5 perform 3/5 writes per source and retain 3/5 hard-location IDs versus 1 in the exact locator; directory, codebook and address atoms are additional costs and their end-to-end memory is not measured. Inverse-load weighted querying did not consistently reverse the loss. SDM3 improves noisy-address resilience relative to SDM1 only in some lighter-load conditions, but loses to the strong exact locator whenever that address is known. The 77 vs 68 result at load 1024 without noise is not a robust cross-condition advantage. Exact source revision remains mandatory; geometry cannot authorize new knowledge. Keep SDM only as an experimental unknown-location proposal generator, not replacement for exact native routing. Next: separate unknown-address retrieval from known-source lookup, and gate all candidates by actual owner evidence. No energy or whole-organism performance claim.
