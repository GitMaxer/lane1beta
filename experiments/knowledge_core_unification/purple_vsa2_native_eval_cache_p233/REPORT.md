# P233 — Native cache exact but speed gate NO-GO

Two fresh actual owners, 610 actual physical training/evaluation ticks including mutation invalidation and intentional exception. 20 teacher/free transactions per mode (10 mixed queries), all 60 query results exact across three modes, full runtime and Python/NumPy/Torch RNG restore after every direct evaluation, same actual full-vocab decisions and tick counts. Both owners 19 hits/1 miss, 114,216,208 bytes written for each cache variant, after real new training cache invalidates, subsequent read exact reference. Actual one-tick exception exact rollback.

| seed | strict native cache sec | default cache sec | full restore baseline sec | speed default vs baseline |
|---:|---:|---:|---:|---:|
|11539|121.80|113.33|116.86|1.03×|
|11549|117.82|109.55|129.04|1.18×|

Exact correctness gate passes; throughput ≥1.2× both owners **fails**. Concurrent CPU load and full digest validation dominate; not a new speed optimization or runtime patch. Retain safe existing cache only where useful; do not bypass rollback to save time. No default.
