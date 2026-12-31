# P199 — Exact packed factor search: CPU gate passed
Replaces P198 irregular bounded gathers with a streaming exhaustive CPU XOR/popcount kernel; no approximation, no pruned candidate, no dense score matrix. For bipolar partial products p and signed integer query q, score = sum(|q|) − 2×(popcount(one-mask mismatches) + 2×popcount(two-mask mismatches)); zero coordinates ignored. Exact top-two scores and first winner index use the same threshold/margin as FP32 GEMM. Fresh native actual source seeds11027/11039, no physical ticks. 288/288 exact full top-two score and decision parity: all192/192 clean/noise correct, all96/96 mixtures refused, no wrong. Unit suite adds 100 mixed-sign random queries, 20 deterministic zero/±1/±2 queries, invalid query/width refusals. Initial pytest relative-import collection error fixed; final 1/1 test passed.

| Width | 64 identities, 294,912 hypotheses | Median speedup vs full FP32 GEMM (six cases across both seeds) |
|---|---|---|
|256|clean/noise/ambiguous|2.32–3.61×|
|512|clean/noise/ambiguous|4.39–6.70×|

16 identities 1.49–3.49×. Packed partial codebook alone 32× smaller than dense FP32 (D512: 266,752 vs 8,536,064 bytes), eliminates 1,179,648-byte dense score matrix. **Measured representation bytes, not process RSS**: comparison class keeps both dense and packed arrays, so lifecycle/precompute and standalone packed storage require next gate. CPU native GCC -O3 -march=native on actual x86 CPU with POPCNT, AVX2, AVX512_VPOPCNTDQ; no GPU or chip claim. Timings are local medians under shared workload, not cross-platform guarantees. P199 passes specified ≥1.2× gate at both widths/seeds/all modes. Candidate for compact standalone implementation and larger-scale stress, not runtime/default activation. No factual or physical motor authority.
