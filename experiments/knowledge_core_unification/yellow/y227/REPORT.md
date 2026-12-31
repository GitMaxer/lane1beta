# Y227 — lossless count plans improve auxiliary storage

**Detached candidate.** Three fresh seeds 9973/10007/10009, 18 actual HKB pages at 256D/512D, two encodings = 36 page decodes and 2,304 facet comparisons. Both reconstructed the exact analytic Gram (array equality) from lossless integer counts, all decoded levels/masks/statuses match stock SVD; max value delta 7.71e-15, zero fallback, independent source observations agree. Three focused tests pass including wider signed counts, corrupt bytes and changed-source same-layout reads. Actual observed plans all fit signed int8 counts; int16 fallback tested independently, not assumed universal.

| Width | Plan | Bytes (aggregate) | Warm generation-checked read ms (aggregate) |
|---|---|---:|---:|
|256|Y225 FP64|1,830,339|17.23|
|256|Y226 FP16|454,335|34.99|
|256|Y227 triangle|145,711|23.54|
|256|Y227 XOR|75,152|38.33|
|512|Y225 FP64|3,635,748|18.94|
|512|Y226 FP16|895,746|42.38|
|512|Y227 triangle|311,745|31.88|
|512|Y227 XOR|157,703|61.37|

Original generation-checked SVD 71.22ms/175.96ms. Triangle improves **both** auxiliary bytes (−67.9%/−65.2% vs FP16) and serving time (1.49×/1.33× faster vs FP16); compared with original SVD 3.03×/5.52× warm. XOR is even smaller (−95.9%/−95.7% vs FP64) but rebuilding the unique-position map makes it slower than triangle. Choose triangle for the measured latency/memory balance; XOR only when storage bound outweighs compute. No changed underlying Atlas/M/evidence bytes. Compile time aggregate triangle 34.44/73.44ms, XOR 46.48/96.18ms; include it in cold workload accounting. Raw measurements in [results.json](results.json). Original SVD remains fallback, numerical field parity isn't bitwise. No native change.
