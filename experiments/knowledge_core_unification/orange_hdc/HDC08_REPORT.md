# HDC08 — fixed-point physical-tick FHRR emission

[Quantized FHRR](https://arxiv.org/abs/2604.25939v2) exposes a path-integration precision limit; [spiking phasors](https://pubmed.ncbi.nlm.nih.gov/39106467/) encode phase in cycle timing; [fractional power encoding](https://arxiv.org/abs/2109.03429) connects phase correlation with shift-invariant kernels. For integer physical ticks, compute `phi=(p*t+origin) mod 2^F` and quantize only the emitted phase. The elapsed-tick counter can advance across silent periods without repeated rounding; the rate/origin basis stays fixed. Split/combined deltas are exactly equal, including uint64 wrap and very large Python integer ticks. This is a fixed-rate time code, not arbitrary trajectory integration or a new native dynamical clock.

108 panels, 3240 lag/anchor comparisons. Mean absolute kernel error from analytic Gaussian kernel across σ=8/32/128 and all anchors (continuous random Fourier finite-D error .0058):

| fractional bits | phase bins | fixed emission error | naive quantized step error | exact output-bin match at t=10^6 |
|---:|---:|---:|---:|---:|
|16|4|.0510|.3416|.2479|
|16|8|.0220|.3415|.1264|
|16|16|.0101|.3290|.0616|
|24|4|.0508|.3416|.9408|
|24|8|.0222|.3415|.8837|
|24|16|.0103|.3290|.7565|
|32|4|.0509|.3416|.9997|
|32|8|.0223|.3415|.9997|
|32|16|.0102|.3290|.9991|

Meaning: 16-bit phase numerator can preserve local relative kernel but loses absolute phase at long elapsed time. 32-bit fixed numerator with Q8/Q16 emission is far safer for replay; low output precision doesn't force loss of small physical tick increments. D1024 rate+origin payload 4,096 bytes at 16 bits, 8,192 at 24/32 bits, emitted code currently uint8 (1,024 bytes), no packed output or hardware measurements.

Historical real credit event receipts: REL_ACQ_7611 and PHASE_ACQ_7613 (two arms), 80 physical events total ×4 fixed seeds ×3 Q values. 960/960 exact split-vs-absolute advancement. On source-restricted timestamp jitter retrieval, 2880/2880 closest eligible receipts per Q, all no ties in this small panel; no broad causal chronology or semantic recall evidence. Grouping by the known source id and actual observed timestamps is a diagnostic; exact timestamp metadata is an easier authoritative route. This phase offers a robust temporal-address primitive for future source-conditioned event windows, not a reason to replace revision/validity metadata.
