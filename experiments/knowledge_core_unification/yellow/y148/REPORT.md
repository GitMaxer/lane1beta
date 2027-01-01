# Y148 exact blockwise full-vocabulary source calibration
Actual independent native Y108 archived W and source drift 3803/3809,
36 sources, all 50,257 rivals. Coupled four-grid and joint 16-grid
source-only scales identical to original Y145. Max absolute FP64
represented margin error 1.16e-14 (coupled) and 7.11e-15 (joint);
all72 selected coefficients per grid exactly equal. Three focused
tests PASS (block boundaries/ties/invalid source targets and input,
positive threshold and deterministic tie).

Three alternating single-thread timed trials per configuration,
tracemalloc observed scratch only, not owner/W/BLAS external memory:

| Grid | Baseline median s 3803/3809 | Block1024 median s | Peak direct → block1024 |
|---|---:|---:|---:|
| Coupled |.21058/.18986|.10251/.08636|32.71→9.34 MB (−71.44%)|
| Joint |.23219/.22047|.17090/.21789|72.38→9.65 MB (−86.67%)|

Coupled reused algebra reduces full-vocabulary matrix products4→2,
2.05×/2.20× measured median. Block512 peak4.67MB, 2.19×/1.79×.
Joint already3 products, block1024 1.36×/1.01×; block4096
1.40×/1.25× at 38.55MB, block512 peak4.83MB but slower fresh seed.
Choose tile1024 as memory/speed compromise, not universal hardware
optimizer. Full rival maximum across every actual vocabulary record,
no shortlist, no inference output restrictions. Isolated candidate
for subsequent native source calibration, not measured whole-organism
performance or native active release. No default/main/shared.
