# M341 exact weighted bipolar scores using bitplanes/popcount

Packed dot represents integer query as base plus common-divisor-scaled bitplanes. Full-atlas AND/popcount accumulates exact signed integer score; no dense key expansion, no shortlist or approximate candidate. Non-byte-aligned prefixes and NumPy 1.26 fallback verified, including all-zero/negative/signed cases and oversized input refusal.

Three independent actual OEWN source panels (two 1024, one 4096), 36 degree-balanced observed subjects, 144 full-vocabulary score digests exact across three repeated controls (864 evaluations). Native NumPy 2.3.5 popcount sum of per-query median times faster over packed key unpack+FP32 dot by 2.22×, 2.21×, and 4.72× respectively, with individual width/degree cases slower. These timings are detached raw score kernels, not path or whole organism. Integrating exact optional mode under full path controls in M343, no default.
