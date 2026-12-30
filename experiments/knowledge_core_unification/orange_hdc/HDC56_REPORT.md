# HDC56 — quaternion noncommutativity does not outperform equal-byte integer MAP

Independent SU(2) quaternion subgroup inspired by GHRR (not full U(m) replication), four fresh seeds, 24×32×5=3840 verified decisions, no wrong pointer released. All trace bytes16,384. Counts /128:

| M/length | MAP4096 FP32 | MAP8192 int16 (equal bytes) | FHRR2048 | quaternion32 | quaternion8 book |
|---|---:|---:|---:|---:|---:|
|128/4|128|128|128|125|125|
|128/8|127|128|128|125|125|
|512/4|82|112|55|80|79|
|512/8|76|113|72|82|82|
|1024/4|40|77|33|42|42|
|1024/8|42|78|41|40|42|

Quaternions preserve order and avoid universal finite-group repeated24 identity. At 1024 repeated products FP32 raw max norm error1.21e-4; renorm every16 brings max1.19e-7, maximum coordinate difference vs FP64 normalized reference ~2.68e-6 (quantized atom version2.92e-6). Initial FP32 inverse check failed at 5e-7; preserved diagnostics, mathematically exact FP64 normalized inverse within2e-15, FP32 approximate not bit exact. Continuous quaternion book 2.097MB at V128, quantized book .524MB but query slower (.654ms float vs7.513ms quantized unpack/normalize) and nearly same recovery. Packed equal-byte MAP8192 only .131MB book, strongest recovery; its simple expanded CPU scorer not optimized. No promotion, preserve finite and continuous group experiments for algebraic reasoning only, never infer authority from product. No native language/energy claim.
