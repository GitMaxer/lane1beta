# Y302 — checked componentwise physical projection with exact fallback, no speed win

For an already observed raw population odd state x and frozen chart U, evaluate native Mesh encoder W using c=xU and precomputed T=U^T W. The real-arithmetic difference is (x−cU^T)W. Split the residual through W−UT and U,T, apply Cauchy bounds with conservative FP64 dot/subtraction terms; compute direct full-coordinate fallback wherever the requested error tolerance is not covered. The independent observed direct FP64 reference checks every inequality; this is a checked numerical certificate, not directed-rounding interval arithmetic or exact native FP32 output. Source/encoder/generation authority remains outside this math helper.

Actual archived Y280 seeds21911 and21913: 608 previously observed target states, 155,648 FP64 reference projected coordinates. The uncapped approximation errors all fall within the checked bound; max actual/bound ratio .339/.361. The direct FP64 result differs from the original native projected odd observation at most 8.53e−7 / 7.62e−7. Zero requested tolerance always uses direct full FP64 operation.

| Requested tolerance | Certified coordinates (two seeds) | Exact fallback | Max error vs FP64 direct |
|---|---:|---:|---:|
| 2e−6 | 6,465 | 149,183 | 4.58e−7 |
| 1e−5 | 36,758 | 118,890 | 2.26e−6 |
| 1e−4 | 108,744 | 46,904 | 2.31e−5 |

At 1e−4, multiplication terms reduce about 67–69%; but naive per-coordinate fallback and masks are slower than strong batched dense matmul at all three settings. Prepared numerical bytes 943,616 vs 311,296 raw input per owner. Do not promote this as an acceleration. The checked bound enables a cheaper row-level policy (Y303) and nested geometry (Y304); insufficient bounds always use exact direct calculation. [Receipt](results.json).
