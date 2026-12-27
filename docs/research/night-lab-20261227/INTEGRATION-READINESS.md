# Night Lab integration readiness — proposed review order, not merge approval

Target main baseline `f1e893dfaef141b40d05b36c35f930352d2c9fbb`.
Round16 integrated runtime checkout `7e72626fd730b9c0cef1be363265b69b188d6f8e`.
Round17 is independent evidence and tests only. Source version and actual
organism state are separate identity axes. Re-exporting the same seed is
not permission to mix source versions, and a passing small CPU test is
not exact-G3 validation or an acceptance of trained weights.

Cumulative runtime/package diff relative to main: 42 paths
(41 modified, 1 new routing-ID helper), 2,931 additions and 542 removals.
Package paths include offline adapters and diagnostics; these are not
all hot-loop changes. There are **no changes under `training/`**,
no checkpoint update, and no new GPU run in this Night Lab.

## PR cohorts and dependencies

Do not merge the entire night branch blindly. Keep related changes and
their adverse tests together; use independent narrow PRs against the
then-current main, verify normal physical/control parity and adverse
case, pin source and state explicitly, and rerun the selected CPU gate.
If cherry-picking only portions touches a shared module, re-run the
appropriate regression and inspect the resulting dependency graph.

| Cohort | Priority / disposition | Basis and gate |
|---|---|---|
| A. Exact native transaction and source/owner provenance | P0, first review | R01 RNG/rollback, R14 exact module manifests and storage spans, R16 staged-artifact pins/rollback destination, R17 equal-geometry cross-slot reproduction. Keep single- and multi-module handoff with source pin, raw state checks, no-op owner identities and bitemporal explicit ownership. |
| B. Independent evidence and data integrity | P0, after A or same coordinated PR | R14 corpus family/split and canonical artifact admission, R16 matched bundle and independent low-fidelity rows, warmup canonical zone/clock and optional final phase receipt. Keep independent gate and measured physical callback timing distinct. |
| C. Native delivery/credit, chemistry and memory contracts | P1, review by actual owner | R02,03,04,05,07–10,12,14–16. Changes often fix real old source behavior, therefore require both adverse and ordinary paired native tests; do not assume entire raw cross-revision state should be identical when intended telemetry or metadata changes. Preserve causal physical receipts, actual no-op/evaluation semantics, no new learning law. |
| D. Scoped exact performance patches | P1 only when measured for applicable owner | R11/12/14/R17: preserve exact raw values and ordinary event order. CPU operation microbench ≠ whole-owner/T4 speed. R17 independently confirms clone count improvement but also retains noisy/slower normal and Mesh arms. Don't promote rejected default Mesh path or combine independent speedup ratios. |
| E. Offline methods and scientific diagnostics | Research only | R05–09,13,15,17: fixed-read content ceilings, response strata, native conditional chemistry, CA3 role cue geometry, exact prefix acquisition, sparse simplex/norm limits. These explain failure modes without proving the actual G3 is impossible or trained. Keep outside living defaults; no new wiring, threshold, artificial role label input, token ban or official trainer replacement. |
| F. Deliberately deferred | Do not merge as fixes | Versioned complete binding inventory incl BPE ordering, historical present-but-stale DHT cache migration, source-prefix dynamics and plasticity rate after warmup, direct-stage V2 artifact drift, any choice of truth/ambiguity threshold, complex/BF16 lazy flags needing explicit materialization, robust native G3 generalization. |

## Next exact G3 diagnostic (only after separate authorization)

1. Preserve exact original checkpoint, seed, full state SHA, actual
   compute device, runtime-source SHA, explicit software/hardware
   identities separately. Repeat prior all A–G integrity preflight for
   this changed source; one receiver, no checkpoint reload to mask
   accumulated changes. Stop on first rollback/clock/credit/observer
   integrity failure. No silent source recertification.
2. Freeze independent dataset, canonical alternatives, family splits and
   actual native BPE IDs. Capture all relevant zone exposures and
   native free-generation preparation, history reset and selected prefix.
   Observed silence is not unobserved evidence. Measure full content
   and true EOS separately, no artificial output masking.
3. Before optimizing, measure actual heldout cue and decoder geometry:
   CA3 normalized inverse-role distances, native competition and DHT
   candidate support separately, pairwise/full-vocabulary signed-margin
   necessary bounds under declared global/per-column caps. Upper bound
   below goal excludes only the specified observed fixed-read/cap
   problem; upper bound above goal is inconclusive, not feasibility.
4. Conditional native response twin: use exact restored baseline,
   positive-support/mass-bounded directions and actual unlocked
   physical routes; reserve unknown prefixes/axes and abstain across
   unresolved branch switches. Distinguish same-prefix native replay
   (observation seam) from actual natural free trajectory.
5. Native quality first: fresh real family-heldout useful content,
   continuation vs true terminal EOS, free-prefix recovery, retained
   pre-existing competence, all-zone corridors through fixed warmup and
   subsequent live learning. Require independently measured minimum
   x, compare physical cost to external pretrain and report evaluator
   overhead separately. No claimed release from synthetic/pinned fit.

Operational rule: no G3 run was initiated in this branch; no new
candidate weight installation or training was authorized by this Night
Lab. This proposed sequence is a research decision aid for Dan.
