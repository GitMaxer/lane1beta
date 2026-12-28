# V523 source-only priority and exact folded drift contract

Unit-only contract. Predicted old score change is norm(r Delta) from an
unconstrained candidate trained on actual new rows; fixed two-per-label selection
can rank by drift alone or multiply by normalized residual rank contribution.
Deterministic ties, no holdout tuning. Exact folded source score-change norm
counts repeated absent vocabulary common columns by multiplicity, matches dense
full-vocabulary ideal FP64 norm without materializing dense W. This enables
selecting original source rows before acquiring current retained source
features. Actual budgeted language acquisition V522 is pending. No new native
source clock in this unit.

[Focused tests](tests.txt).
