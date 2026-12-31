# P107 — certified approximate screening, exact final ranking

Combine Wave15A bounded content search (metadata lower bound) and P105
compact shared factor (geometry recovery). Exact SVD remains the final
authority for returned scores, ties, thresholds and candidate ordering.
No requested identity, extra flat payload or authoritative fact.
On each eligible page first use the exact mask bound, then approximate
factor score lower bound; only skip exact SVD if *every* eligible score
provably exceeds the current exact top-k and tie cutoff. Use conservative
error from both verified residuals, admitted condition limit, simplex
normalization and the distance metric. Corrupt/missing optional plan
falls back to exact SVD, never a guess. Same budget/coverage semantics.
If mutable generation becomes stale, refuse. Compare actual Wave15A
bounded search exactly (except decoded pages) on all test cases.
Benchmark small/mixed masks vs dense same-mask candidate loads on
three seeds, 256/512 width, repeated queries; include cache build and
bytes, full SVD count, factor count, exact final parity. No deployment.
