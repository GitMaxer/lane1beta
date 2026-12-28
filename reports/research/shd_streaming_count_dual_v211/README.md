# V211 — Matched acoustic dual Gram count replay

Frozen V210 dual solver, matched V195/196 source/feature SHA, actual28,800 native acquisition ticks15,841 spikes. Across chunks1/4/8/16/30,80/80 prediction parity and zero or sub-FP32-step logit differences, exact old/new14/12. Dual Gram/RHS64,000 B vs primal153,768 B (2.40× lower statistic storage). Chunk1 pair design2,064 B; actual repeated payload59,040 B vs single-pass960 B and CPU85ms vs ~.5ms dense; large chunks less costly. Explicit small-data tradeoff; no broad memory or throughput release. 
