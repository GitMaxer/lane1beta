# V368 actual native causal temporal exit

Actual native spiking receiver, exact source and native raster digests from V249/250. No fabricated latent spikes; run the native physical clock only until a causal stop, verify bit-exact matched raster prefix. Full-horizon linear classifier, binary spike continuation count/first-latency paired bound and conservative standard CPU float32 dot product/latency rounding allowance. A strict bound certifies only final raw class decision under these assumptions, not correctness. Actual unit refractory gap 3 verified in full rasters, tightened future count independently per neuron/window, 16 checkpoints. Inclusive online time includes bound computation; baseline reacquired physically. Per-winner lazy suffix tables exact measured decisions, persistent cache bytes in summary; memory overhead is substantial. 

|Owner|n|Full correct|Online correct|Early|Full clocks|Online clocks|Baseline ms|Online ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|3709|40|14|14|23|4800|4330|3102.28|3348.99|
|3719|40|14|14|32|4800|3945|3353.51|3165.29|

Sources: [Knowing When to Stop / SpikeCP](https://arxiv.org/abs/2305.11322), [CATE temporal exit, preprint](https://arxiv.org/abs/2612.18185), [Dynamic Confidence ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_Unleashing_the_Potential_of_Spiking_Neural_Networks_with_Dynamic_Confidence_ICCV_2023_paper.pdf). Our continuation bound is independent of those algorithms and not conformal classification coverage.

Raw machine-readable receipts: [summary.json](summary.json), [raw.json](raw.json).

Research-only, no execution/release permit; no production default, no private/G3/GPU claim.
