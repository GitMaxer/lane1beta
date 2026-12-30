# HDC65 — exact masked Walsh full-vocabulary cleanup

12 complete panels (4 seeds×V128/4096/50257; D4096); 1,743,392 integer scores equal across same-codebook optimized packed C++ LUT, NumPy FWHT and C++ FWHT; 435,848 independently forward-generated dense int64 oracle scores exact. Inputs extreme int16, no numeric quantization approximation. Two contract tests including full 50257 and extrema. This is a new detached pointer codebook, **not** replacement of actual learned token embeddings/codebook or native runtime.

| V | original same-code packed bytes | masked Walsh bytes | packed LUT median ms | NumPy FWHT ms | C++ FWHT ms |
|---:|---:|---:|---:|---:|---:|
|128|65,536|512|0.700|0.253|0.060|
|4096|2,097,152|512|5.047|0.403|0.104|
|50257|25,731,584|6,656|41.110|2.427|0.596|

Full book **~3,866× smaller numeric book-only**; exact C++ cleanup ~69× faster than optimized packed same-codebook scorer on these queries, CPU one thread, not whole organism or GPU/energy. Separate 8192B trace, 16,384B C++ temporary, 201,028B output. Within block exact orthogonality; full 13-block cross spectra max310/4096=.07568, no cross duplicate/antipod, no >.1. Cross spectrum is shared by XOR row indices, not independent pair samples.

Synthetic recall with same source keys/values, 128 queries each per V/load: V50257 M64 both 128/128; M256 Walsh62/128 vs random51/128; M1024 Walsh2/128 vs random4/128. V4096 M256 both88/128; M1024 Walsh10 vs random6. V128 M256 Walsh114 vs random115; M1024 Walsh44 vs random40. Not universal recall improvement; severe overload persists. HDC66 sharding under explicitly conditional occupancy and source proof, HDC68 exact low-coherence bent alternative. No runtime default/semantic claim.
