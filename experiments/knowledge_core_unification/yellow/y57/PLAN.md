# Y57: fixed-dose balanced combinatorial refinement of source utility
Y36/Y43's training-only greedy utility has strong native outcomes but
may miss complementary source updates. Frozen score landscape has
nonlinear positive-margin reserve and logistic utility; set sum of
previous local rank-one updates is order-independent only in this
detached forecast. Test deterministic within-context exchange
refinement starting from fixed greedy set, then order chosen set
by original sequential greedy rule. Never change total dose, quotas,
source eligibility, labels, or last actual training gradients.
Exhaustive exact balanced two-context oracle wherever <=10000 sets;
larger phases use bounded best single exchange, certify 1-swap local
optimum or explicitly report budget stop. Evaluate every actual Y43
corrected seed3761 arm's training-only pre-rehearsal snapshots and
two Y36 independent seed snapshots. No held outcomes used.
