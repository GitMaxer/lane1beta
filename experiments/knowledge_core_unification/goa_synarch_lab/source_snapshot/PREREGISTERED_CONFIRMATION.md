# GOA Lab L1 confirmation

Pilot 8/8/8 worlds: adaptive depth modest normal-world gain, not under drift.
Do not treat this pilot as acceptance. Freeze this confirmation before reading
the new held seeds and conduct the following independently:

- 12 fit + 12 held + 12 drift worlds, 384 queries each, at 20×20 (400) entities,
  64D. New root seed 2027010202. Each policy exactly 16 probe slots per query
  on average. Count edge records, empty lookups, geometry scores, index accesses,
  wall clock and early proof termination; equal slots ≠ equal compute.
- Compare learned mode-only, depth-only, joint mode/depth, strongest fixed-16
  selected on fit, depth-conditioned fixed, static budget mixture, exact held
  action-quota shuffles and held-only oracle fixed-16 ceiling. Depth-only may
  use a learned budget but must use the single fit-selected mode per budget.
- Challenge geometry law under fresh graph drift: independently generate
  trusted singleton wrong facts (1–4%) and conflict; a certificate matching
  observed facts must not be equated to semantic truth. Penalize false proofs.
- Record per-world paired gains against fit-best fixed and against quota shuffle,
  simple (depth=1) and complex (depth=2–4) separately. World, not query, is
  independent experimental unit. Report exact sign counts and bootstrap 95% CI
  over world-level mean paired differences. No positive acceptance on a
  population with point-estimate degradation, even if ordinary worlds improve.
- Track proof versus hypothesis versus abstain; wrong hypothesis −0.5,
  correct hypothesis +0.4, correct/certificate-valid proof +1, false proof −2.
  Also derive alternative proof-first and accuracy-first scores from counts.
- Run a separately seeded capacity stress: 40×40 entities, 128D, 384 queries/world,
  6 fit, 6 held, 6 drift. Fit local relation geometry and route model anew; this
  is scaling, not zero-shot transfer. Export portable benchmark script.
- No native language, energy or neuromorphic claims. No source graph writes.
