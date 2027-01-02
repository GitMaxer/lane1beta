# G39 – partial multi-hop transport without hidden intermediate fill

For observed overlap B(y-o)=z, next ranked map gives target overlap yᵀP.
The unknown intermediate complement could alter any output direction
unless W satisfies (I-BᵀB)PW≈0. Compute numerical nullspace, retain
only invariant W, target basis WᵀQ and propagated coordinates
(z+Bo)ᵀBPW. Explicit intermediate source/target chart identity required;
each map support independently rebuilds from actual current HKB frames.
No held intermediate observation, no filled intermediate vector, no graph
traversal. All outputs conditional on fitted maps; numerical tolerance
reported, never facts or native execution. Refuse if no supported output
direction. Endpoint revocation local; any dependent hop support stale
refuses the whole path.

24 actual HKB controlled two-hop isometric worlds:
- Aligned known directions: 72/72 conditional rank2, unknown0,
  median held overlap error4.28e-17.
- One shared direction: 72/72 conditional rank1, unknown1,
  error2.76e-17; naive origin-filled full target error .02685.
- Orthogonal unknown directions: 72/72 refused; naive origin-filled
  full target error .05634 (unwarranted complete prediction).
- Aligned wrong held source: 72/72 rank2 conditional despite
  actual error .07071, as expected; still not truth.

Actual132 HKB calls/panel; direct target observed audit12 if available.
Benefit is structurally honest composition when intermediate target is
unobserved, not speed or arbitrary full reconstruction. Strong next
step explicit conditional per-hop error propagation and leakage bounds.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_partial_transport_path
