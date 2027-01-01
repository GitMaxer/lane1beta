# A09 · 64D → 256/512D: measured source expansion vs width alone

Pinned real HAPT 29 subjects/174 events; 12 new participant-disjoint
split seeds 7901..7912 (same population). 64D prefix A07 guarded learned
mass frozen; additional 192/448D spectral features derived from actual
576D trajectory, using 16D PCA trained on FIT participants, then random
Fourier projection. 256D prefix of 512D identical by construction and
64D prefix verified bit-for-bit. Additional sensor data are required;
nothing reconstructs missing information from C64. This is detached
source-supplied geometry, not yet source-current transport authority.

Control same 64D prefix with additional unweighted spectral bands of
the original five summary coordinates (not an optimized wider learned
metric; this isolates one width-only extension). Strong controls actual
raw PCA16 and equal-width random linear projection of the SAME full
source, Gaussian similarity with original FIT median scale.
720 held queries per mode, exclude same participant as A08.

| width / mode | kernel RMSE | top1 | top5 | chart bytes FP64 | point bytes FP32 |
|---|---:|---:|---:|---:|---:|
|64 frozen|.16456|.2917|.8153|1344|256|
|256 width only|.21065|.3028|.7986|5184|1024|
|256 source FPE|.09471|.5611|.9597|91968|1024|
|512 width only|.23105|.3056|.7875|10304|2048|
|512 source FPE|.08720|.6028|.9778|108352|2048|
|PCA16 raw|.08313|.6500|.9903|78336|64|
|256 raw random|.02603|.8194|.9972|1179648|1024|
|512 raw random|.01820|.8764|1.0000|2359296|2048|

New measurements matter, not width alone. Source FPE improves substantially
over C64 but raw PCA16 is both smaller and better for this retrieval task.
Raw random projection best retrieval, at much larger explicit chart
metadata (seed-regenerated projection memory/compute tradeoff separate).
FPE value must be demonstrated in local transport, compositional
operations, source lifecycle and noncommutative geometry. Do not select
FPE as best raw trajectory retrieval. Repro: same HAPT archive, module
benchmark_hapt_expansion.
