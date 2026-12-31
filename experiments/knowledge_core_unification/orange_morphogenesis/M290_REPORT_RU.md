# M290 — role-bundle cross-talk correction versus actual raw INT8 cache

Six actual actor-separated panels,691 held sequences, FIT ~89–93. Same authentic HKB source trajectory records. 128D role-bound vector INT8 + learned actor-balanced FIT residual PCA coefficients INT8 to correct unbinding cross-talk. Independent CAL nearest actor selection. Raw fixed-scale INT8 comparator uses188B, four signed47 states, and no per-record scale. Bundle uses128B+4B scale, correction k+4B scale; shared correction PCA basis FP32 bytes included, random common projection generatable from seed. Original HKB exact authority retained.

| Format | held joint forecast MSE | mean FIT reconstruction MSE | per-record / learned basis bytes |
|---|---:|---:|---:|
| raw FP32 |.049931|≈0|752 /0|
| raw INT8 |.049921|.00000475|188 /0|
| bundle128 INT8 |.052935|.049668|132 /0|
| bundle+16 residual |.050203|.014606|152 /12032|
| bundle+32 residual |.050080|.005829|168 /24064|
| bundle+48 residual |.049927|.002246|184 /36096|

16-residual error only .57% worse raw INT8, per-record 19.1% smaller; shared basis erases saving on this sample (logical total25864 vs17108). Byte break-even ≥335 sequences for16,1204 for32,9024 for48. Under same per-record budget raw PCA can reconstruct almost exactly here but shared basis ~68kB, no overall benefit. M293 expands actual FIT memory near335 without changing source cap. No whole RAM or throughput claim; actual provenance separate. [KIT](https://doi.org/10.1089/big.2016.0028).
