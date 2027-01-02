# B02 prospective experiment

After GOA-L1, freeze the following before unseen B02 panels.

- Train solely on observed FIT direct/composed path audits, never synthetic hidden
  truth. Hidden truth only in independent final evaluation. Explicitly report
  the imperfect calibration proxy and observed coverage.
- Strongest fixed refine16; learned depth 8/16/24 (refine only), protected depth-1
  exactly refine16; observed-diagnostics OOD guard (normal FIT worlds only).
  Leave-one-world-out nearest-neighbour conformity threshold 95th percentile.
  World/context diagnostics from independent observed calibration subjects:
  direct/component coverage, mean fanout, harmonic coherence, observed
  direct-vs-composition agreement when both exist, paired coverage, conflicts.
- Budget exactly 16 source/probe slots per query on average, no prefix overspend.
  Admission knows only number of remaining eligible descriptors (batch metadata).
  Never peek at future labels. Use fixed-simple and guard-fixed at all times.
- Compare ungated depth, protected-only, guarded, a depth-length heuristic
  (protected), exact quota shuffles within eligible descriptors, and static
  refine16. Measure full budget, productive prefix, all primitive counts.
- Evaluation populations: 12 FIT + 12 HELD + 12 DRIFT, 384 queries/world,
  400 entities, 64D, fresh root seed 2027010217. Additional scale: 6/6/6,
  1600 entities,128D, 384 queries/world, seed 2027010218.
- Strong acceptance requires positive HELD paired mean vs fixed with world-level
  CI > 0, no simple-policy changes, nonnegative drift mean vs fixed, and no
  increase in false proofs. Conservative fallback may eliminate adaptation:
  report exactly how many contexts/queries routed and whether usefulness remains.
- No native, hardware, language or energy claims. Preserve graph authority;
  no held-label model updates; no branch or Kaggle changes.
