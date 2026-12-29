# W16 preregistration: learn compositional algebra, not geometric memorization
Fresh seeds 6101, 6107, 6113, 6121, 6131, 6133, 6143, 6151.
Three known observable axes (4,5,3), 60 combos, disjoint fit24/validation12/test24.
Budget 12 or 24 fit combinations, two actual source events per observation.
Seven target families: single-axis, unlabeled cyclic5 additive pair, randomly
relabelled XOR2, piecewise local rule (first axis chooses independent additive
chart), sparse random interaction, random arbitrary map, hidden context with
opposed endpoint under identical observed coordinates. Output cardinality
known (schema), latent categorical permutation and relation subsets unknown.

Arms:
- exact global categorical lookup W15 style;
- compositional modular-linear system over prime fields 2/3/5 using one-hot
  coordinate incidence, enumerate all output-symbol permutations except
  fix latent shift by first symbol=0 (no output-order oracle). Predict only
  if query vector is in span of observed equations, and all surviving
  validation-consistent algebraic candidates agree. Unknown/contradictory
  support refuses.
- local chart algebra: candidate splits on each one source axis; each group
  independently fits same algebra and validation checks every available
  query; all surviving candidates at selected tier must agree. Minimum 2
  distinct observed source combinations per local chart. No direct true
  split axis supplied. Do not select alternative based on test.
- strong one-hot logistic regression and ExtraTrees (fixed hyperparameters),
  ungated and validation-only selective. Validation gates require >=3
  distinct validation combos, zero observed wrong for threshold, freeze;
  use no gate for contradictory training source except explicitly refused.
- Original numeric output labels are permuted independently for each world
  and family. Prediction output uses inverse witnessed symbol permutation.
  Wrong, correct and refusal reported separately with test counts. Use
  exact finite-field arithmetic, deterministic source split, fixed seeds.
  No native runtime, no population guarantee. New synthetic experiment
  after W15, not a reconstruction of prior W13/W14.

Pre-unblinding correction: initial implementation preferred any compatible
global algebra (including zero validation prediction), contrary to stated
rule requiring observed validation coverage. Preserve original code/output.
Corrected implementation checks consensus has at least one accepted validation
coordinate, then considers local charts if none. No outcome was read before
this correction. All other parameters unchanged.
