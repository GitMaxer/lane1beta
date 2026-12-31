# P345 — sparse bank under norm clipping and growing constructed support
Actual P333 64 physical feature rows, constructed full-vocabulary score and target stream (no native physical ticks or semantic claims). All update rival and pre/post top1 outcomes equal at every step in all eight arms.
| Updates | Support | Norm clip count | Norm variant | Max post-score diff | Exact final weights | Dense/sparse component time |
|---:|---:|---:|---|---:|---|---:|
|128|255|126|ordinary FP32|2.62e-06|False|3.99×|
|128|255|126|sorted FP64 canonical|0|True|5.53×|
|512|1019|510|ordinary FP32|2.15e-06|False|2.26×|
|512|1019|510|sorted FP64 canonical|0|True|2.71×|
|1024|2013|1005|ordinary FP32|3.81e-06|False|1.32×|
|1024|2013|1005|sorted FP64 canonical|0|True|1.66×|
|2048|3963|2030|ordinary FP32|5.72e-06|False|0.96×|
|2048|3963|2030|sorted FP64 canonical|0|True|1.27×|

Conventional layout-dependent FP32 norm under active clipping gives nonzero numerical error (max 5.73e−6 score, 3.58e−7 W) without any top1/rival mismatch; do not claim universal byte parity under clipping. Canonical sorted active-column FP64 norm yields exact every full-score pre/post comparison and final reconstructed W across all four constructed tests, up to 3963 active columns and 2030 actual clipping operations. Dense full active-index scan makes canonical reference slower; reported time measures component score+update only (rival extraction/diagnostics excluded), not actual P343 end-to-end fit comparison. Ordinary sparse speed crosses below1× at high support in this constructed stress, so runtime selector should be workload/occupancy-dependent; large supports cannot promise speedup. Candidate-only, no native or GPU activation.
