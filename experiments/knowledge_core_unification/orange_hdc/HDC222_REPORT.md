# HDC222 — четность ядра vs степень: доказанное ограничение и parity-separated budget

Gaussian unit correlated X,Y with correlation r; normalized coordinate kernels (large feature count): raw square (1+2r²)/3, unsigned |z| 2/π(√(1−r²)+r asin r), signed-linear r, signed-square z|z| kernel 2r√(1−r²)/π + 2(1+2r²)asin(r)/(3π). The latter follows from Gaussian differentiation, derivative 4 E|X||Y|/3, and K(0)=0. Centered square gives r², centered absolute subtracts 2/π and divides by 1−2/π; centering does **not** solve antipodal ambiguity. Fixed-width half odd + half centered even has ideal (r+r²)/2. See [preregistration and primary sources](HDC222_PREREG.md).

Two new independently initialized actual native 64×256 bases (seed22201/22203), two fixed Gaussian controls, 2 sampling seeds × 7 correlations ×256 pairs each. Native finite-width mean absolute theoretical errors 0.0006–0.0027 across modes, Gaussian0.0008–0.0024. Orthogonal (r=0) mean square .3384; abs .6371; centered square .0020; centered abs .0004; signed linear −.0025; signed square −.0013; mixed −.0021. Antipodal r=−1: all even +1, both odd −1, mixed ~0.

**Fixed same 256 dimensions, identical TRAIN examples, two ridge heads**. Exact antipodal noisy pairs; one task requires same identity for opposite orientations, second requires distinct identities. Loads 16/64/128, 2 train noisy pairs/prototype, 5 held pairs × 3 noise levels, 2×2 native basis/data seeds, 24,960 held examples per mode per head aggregated over native conditions.

| Mode | orientation-invariant correct unique | orientation-sensitive correct unique |
|---|---:|---:|
| Raw square, absolute linear, centered square, centered abs | 24,960/24,960 | 0/24,960 (ties) |
| Signed linear, signed square | 0/24,960 (ties) | 24,960/24,960 |
| mixed 128/128 odd linear + centered square | 24,958/24,960 | 24,960/24,960 |

Gaussian controls similarly: single parity head fully collapsed in the corresponding mismatched task, mixed near perfect. This is a deliberately controlled, relatively easy synthetic task; numbers are not a capacity limit, not organism recall or natural language. The algebraic zero/tie result is expected for exact antipodal pairs: even features cannot distinguish orientation; odd-only linear readout trained with balanced identical labels on ± pairs cancels the invariant target. Nonantipodal native context, other decoder blocks and source masks can break these symmetries; the actual organism is not proved to obey the isolated model. Fixed-width dual parity (previous mixed geometry in HDC204, now paired-task evidence) is a promising candidate for preserving both relation class and direction without doubling feature dimensionality. Next stress: clustered near-collisions, greater loads/noise and budget partition; no held-based choice. HDC223 actual 2×2 native experiment stays separate.

[Raw evidence](HDC222_RESULTS.json). 2 component tests pass. No whole-native speech or energy claims.
