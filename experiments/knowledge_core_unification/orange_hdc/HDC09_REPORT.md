# HDC09 — fused packed integer scorer at full candidate inventory

Independent local C++ weighted popcount kernel motivated by [Snyder et al. v2](https://arxiv.org/abs/2604.25939v2). HDC07 showed Python dispatch costs more than optimized complex dot. This kernel fuses all sign-plane contributions in a single native call using explicit uint64 packed codebook and int64 sums, no vocabulary pruning or altered score. `-O3 -march=native` experimental host build, only source in repo; no external implementation copied or energy test.

40 panels, 4 seeds ×2 loads ×5 shapes, 32 queries each, **15,028,480 exact full-column integer scores**, all equal to NumPy packed, complex single query, and complex batched matrix products. Vocabulary size 50,257 matches Lane 1 token inventory size but codebook/pointers are synthetic; this is not a native language model result. Comparison uses the same Q4 representation in all three paths.

| M | D | candidates | NumPy packed / fused time | complex single / fused time | complex batch / fused time |
|---:|---:|---:|---:|---:|---:|
|128|512|128|2.05×|0.13×|0.07×|
|512|512|128|2.09×|0.09×|0.03×|
|128|512|4096|5.49×|3.06×|0.64×|
|512|512|4096|6.17×|3.25×|0.46×|
|128|2048|4096|6.52×|5.79×|1.17×|
|512|2048|4096|7.48×|6.72×|1.16×|
|128|512|50,257|11.01×|6.57×|1.07×|
|512|512|50,257|11.75×|6.18×|1.09×|

At full candidate inventory packed book+state 6,434,944 bytes vs same Q4 complex 205,856,768 bytes (~32.0×); median fused 3.013 ms (M128) / 4.009 ms (M512) per query. This implementation is slower for small books and complex batching nearly removes large-book throughput advantage: sensible use is latency-sensitive large cleanup, not automatic universal replacement. Codebook build was measured separately, process peak RSS includes simultaneous arrays and multiple panels, not clean memory comparison. CPU timings were interleaved but native research running in background may add noise; repeat on target machine before release. No GPU/energy measurements or claim of preserved non-Q4 FHRR precision.
