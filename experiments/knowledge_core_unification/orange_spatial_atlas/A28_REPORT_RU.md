# A28 · Batch local contribution construction, exact canonical sums

Three new source owners/corpora9201..9203, real BPE/UD observations,
64 source updates each. Batch only elementwise phase role binding,
same fixed binary addition, same ordered leaves. 1179648 exact root
coordinate comparisons and all final full rebuilds exact.
Cap64 geometry memory unchanged vs A27; measured median CPU update:
| block | scalar median (µs, across panels) | batch median (µs) | speedup |
|---:|---:|---:|---:|
|1|154|161|.95x|
|4|439|193|2.28x|
|16|1888|231|8.24x|
|64|5737|362|15.83x|
Block16 32KB cache vs 512KB full, ~231µs vs full scalar154µs.
Block64 8KB cache ~362µs, overhead not whole organism energy/time.
Batch not useful at one leaf; keep optional policy.
