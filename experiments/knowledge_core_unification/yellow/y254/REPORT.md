# Y254 · Qualified learning of co-observed facet association

The shared HKB stores typed factual states and learned relation operators. Y251–253 preserve unknown dependence as sharp bounds; Y254 asks when actual current paired observations can support an empirical association hypothesis rather than assume independence.

A cohort is restricted to one directed scope/context/date/predicate/role and two facets. Every entity must have current source-qualified factual field matching 256/512D recovered M. Require each corroborating row to actually attest both categorical values in the same event, not two separately attested marginals. Require enough distinct declared groups, exact same-record source receipts, disjoint fit and validation entity/source/group identities, and recorded fit/validate partition. Count each entity once, regardless of redundant witnesses. Population hypothesis only: 3×3 count with fixed Jeffreys .5 pseudocount per cell. Equal-information independence control uses the learned joint's exact two marginals. Admit candidate only if independent calibration mean paired log-loss gain ≥.02 and one-sided paired sign-tail ≤.05; no inference for unqualified candidate. This is a declared cohort hypothesis, not proof of actual independent sampling or an individual factual probability.

## Verification
36 fresh actual HKB owners, 3 seeds × 256/512D × 64/128 fit entities × 3 population laws; 3456 fit entities + 2304 independent calibration entities, 11,520 active source receipts; held 18,432 never entered M. Exact counter tallies. Three named tests: 256/512 exact count, true actual revision, old plan refuse, split leakage, real revocation, separately corroborated marginals (both remain recoverable but not joint), altered plan refusal.
- Independent population 0/12 qualified, empirical joint held NLL2.22745 vs equal-info independent2.20815, so withhold rather than overfit.
- Stable strong diagonal correlation 12/12 qualified, held NLL1.47506 vs2.20276; true-law TV .07875 vs .56261.
- Stable cyclic correlation 12/12 qualified, held NLL1.48791 vs2.20693; true-law TV .08130 vs .56120.
- **Distribution shift is not solved:** same trained diagonal/cyclic models, changed unseen association despite unchanged marginal law: held NLL4.03784/4.25371 vs independence2.21333/2.21726. Association must be explicitly contextual and requalified after shift; no automatic use outside qualified cohort.
- Actual same-source revision updates one joint tally exactly after refresh; stale old model refuses. Real definitive revocation removes support, not silently reweighted. A wholly separate partial-claim fixture initially had ambiguous event identity; corrected test to same event identity so both standalone marginal facts recover, then demonstrate absence of a joint witness. No thresholds changed.

No runtime training or factual/actuation authority. The model is a detached learned population statistic derived from actual M, not a second KnowledgeBody, and does not replace current robust bounds.

Reproduce: `OPENBLAS_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.yellow.y254.test_cohort`; `python -m experiments.knowledge_core_unification.yellow.y254.benchmark /tmp/y254.json`. [Raw data](results.json).
