# W15 active acquisition of conditional relation coordinates

Eight fixed seeds, 18 held-out observable combinations per seed, two actual
source events per combination (288 paired source comparisons per arm/dose).
No acquisition of final test or validation labels. An intervention on every
validation and test endpoint left the complete acquisition order unchanged.
4/4 focused tests pass. No rereading of test evidence to choose a policy.

- At budget 12, the active acquisition improved XOR-like relation correct
  coverage to 74.3% versus 50.7% random and 70.8% coverage-only, zero observed
  wrong at that dose. At budget 16, 79.2% versus 63.9% random and 75.7%
  coverage-only. This is measured in known synthetic worlds, not native.
- One-axis relation is 100% correct at budget 8, and constant 100% throughout.
- Hard two-axis relation only 29.2% correct at full acquisition; sparse
  interaction **0%** at full acquisition. All five deterministic relations
  jointly correct 0% at full budget; the model refuses the complete tuple.
  This is a material limitation of global-minimum-order lookup: a single
  exception invalidates the entire subset hypothesis, even if a large local
  subregion is regular. Additional evidence may *reduce* unsupported coverage
  (early apparent exact 0.7%–1.4% disappears).
- Unobserved conflicting hidden context correctly causes refusal for relation
  six at every dose. Dense nearest baseline has 27.8% wrong at full dose.
- Full-budget dense baseline 2.1% correct jointly (five stable relations),
  25% wrong, 72.9% refusal. Conditional baseline 0% correct, 0% wrong,
  100% refusal. This is neither a complete-system gain nor a calibrated risk
  statement. The dense comparator is a simple Hamming-nearest baseline, not
  a strong learned model.

Next: independently test local condition trees and compositional modular
operators against strong nonparametric baselines, with fixed capacity
and control for falsely generalizing unobserved conflicting hidden context.
