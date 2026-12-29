# W16 compositional algebra of classified coordinates

Independent eight seeds, 384 heldout source comparisons per family and dose.
Each categorical symbol is randomly relabelled; output cardinality is given
by schema, underlying cyclic relation and relevant axes are not given.
The model fits exact modular constraints from observed coordinate/endpoint
pairs. Enumerates output permutations after eliminating translation gauge,
admits a prediction only if the heldout coordinate incidence is in the row
span of observed equations; rejects candidates with contradictory validation
answers and requires agreement across surviving candidates. No source event
or label from final test is used.

**Key result:** after only 12 observed fit combinations, direct finite-field
algebra correctly recovered 94.8% of each of the single-axis, permuted
additive-pair, and permuted XOR relation, no wrong in these three families.
At 24 fit combinations, 100% in all three (384/384 each), zero wrong.
Global lookup at 24 fit: 100%, 18.2%, 55.2%. Strong ExtraTrees at 24:
100%, 45.8%, 75.0%; logistic 99.0%, 13.0%, 46.9%. Validation-gated
ExtraTrees 94.8%, 0%, 38.5%, with 8.3% wrong XOR; gated logistic
85.4%, 0%, 0.5%, 1% wrong XOR. This demonstrates that relational
operators can expose combinations not represented by an explicit stored
coordinate, in a world whose actual law belongs to the tested hypothesis
class. It is not a result about arbitrary semantic relations.

Local charts at 24 recover 26.6% of piecewise modular relation, zero wrong,
vs 0% global. Ungated ExtraTrees 21.4% correct, 78.6% wrong; logistic 19.8%,
80.2% wrong. Local sparse random interaction 9.9% correct, **3.6% wrong**
despite zero observed validation errors; global refuses. Dense baselines
have substantially higher coverage for irregular cases, and higher risk.
Random arbitrary relation and actual opposed hidden context refused by
algebra. Explicit contradictory source guard applied equally to dense heads.
At 12 fit, global sparse candidate 10.9% correct and 1.6% wrong; at 24
global refuses all. Finite heldout evidence exposes false regularity.
The correct rule family is an inductive bias, not emergent proof of syntax
or knowledge, and no universal risk guarantee. No runtime changes.

5/5 focused tests pass. Pre-unblinding correction to local/global preference
recorded in prereg. Original and corrected output are byte-identical:
SHA256 9aabfceec8627c29fa5958b6b05edc5916eec1ca87d3dd78f0934bd1cb2e8e95.
