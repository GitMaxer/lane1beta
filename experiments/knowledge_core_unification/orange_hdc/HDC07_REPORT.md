# HDC07 — quantized phase with exact packed retrieval

Source: [Snyder, Poursiami, Parsa, v2 (2 Dec 2026)](https://arxiv.org/abs/2604.25939v2), reported quantized FHRR and HyPack with mixed precision. This is independent Q4 bitplane arithmetic, not their compiled kernel or hardware/energy reproduction. Phasor signs u=cos+sin and v=cos−sin are bipolar; phase rotation is sign/swap; exact real dot = (U·u + V·v)/2. Two packed bits per pointer component, signed int16 accumulator planes, checked overflow. Exact weighted popcount on signed-bit planes. 3 unit tests include dimensions 1/63/64/65/257/1024, 42 arbitrary Q4 key queries, exact dense integer/Cartesian parity and bounds.

108 panels (4 seeds × 3 loads × 9 configurations), three paired jitter settings on each query, full candidate book of 128 pointers. All packed integer scores equal exact expanded integer and Cartesian Q4 scores. Quantization evaluated on artificial angle data, not physical spike timing. At M512 (2048 query observations per precision/geometry/jitter):

| Representation | logical book+state bytes | no jitter | π/16 jitter | π/4 jitter |
|---|---:|---:|---:|---:|
| FP32 complex D512 |528,384|275|262|148|
| Q4 D512 packed |18,432|271|271|116|
| Q8 D512 byte indices |69,632|279|258|153|
| Q16 D512 byte indices |69,632|269|248|139|
| FP32 complex D2048 |2,113,536|1248|1193|695|
| Q4 D2048 packed |73,728|1207|1208|558|
| Q8 D2048 byte indices |278,528|1248|1226|606|
| Q16 D2048 byte indices |278,528|1249|1198|694|
| Q4 D8192 packed |294,912|2042|2042|1795|

At D512, packed Q4 storage is 28.7× smaller than complex (including wider accumulators), but same-D jitter hurts. D8192 Q4 wins capacity under a smaller logical storage budget, not equal computation. Q8 and Q16 retain a byte index per dim in this test, then materialize a complex working book, not a fully packed scorer. Q4 jitter below half bin can disappear entirely; do not conclude superior analog jitter robustness. At M512, zero-jitter packed vs integer dense: D512 0.33×; D2048 1.0×; D8192 1.77×. Versus optimized complex NumPy dot, current Python unpack/bitplane dispatch is slower (0.03/0.18/0.33×). Store-size advantage does not establish speed. Follow-up HDC09 will test compiled fused integer scorer and full 50,257 candidate inventory.
