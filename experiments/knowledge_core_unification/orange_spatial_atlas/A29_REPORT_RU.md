# A29 · Canonical lazy phase source: exact and compact

Instead of resident 50,257×256 complex128 phase table, keep actual
canonical 8×5 uint8 BPE address row (2,010,280 B) +131,072 B
nested Fourier basis. Evaluate observed source phase only for requested
IDs; undefined phase refuses; no reconstruction from C64. Source
generation and exact immutable source bytes bound to source pin.
Across three new owners9301..9303: 77,194,752 actual phase coordinates
exact, 48,246,720 base/nested prefix coords exact,737280 root coordinates
exact against dense source. Source storage205852672→2141352 bytes
(~96.13× smaller). Same actual source update workload, cap64 batched:
block1 dense167us vs lazy183us; block4 193 vs231us; block16 241 vs348us
(median representative). Source table shared across banks, full-vocab
candidate scoring separate. No claim whole-model 96× or native speed.
Initial test relative import bug fixed by actual absolute package
reference. Source immutable, no gate bypass.
