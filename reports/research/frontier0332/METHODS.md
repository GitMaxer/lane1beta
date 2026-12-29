# Reading the 03.3.2 experiment

[Locked design](https://github.com/GitMaxer/lane1beta/blob/75446e485f037439be80b721b306da327bf6a045/reports/research/frontier0332/README.md)
· [Native run](https://github.com/GitMaxer/lane1beta/actions/runs/52419703175)
· [03.3.1 baseline](../frontier0331/RESULTS.md)

## Two different experiments

1. **Free generation.** The sensory intervention receives only text and a
   native encoder, along with the original decoder query. It acts after CA3
   selection. Token scores and labels are read by a separate observer. The
   original 03.1 capture checks the winner path, frame accounting, vocabulary,
   parity with the physical read and restoration of the owner's state.
2. **Offline measurement.** After generating the answers we compare angular
   distances between real states. Within each family all 15 distances are
   available subject to event support. The keys, clauses and averaged values
   are additional constructed controls. A structural identity match is expected
   by design and says nothing on its own about the decoder. No offline estimate
   can alter a decision.

Each of the four fresh CPU instances receives 36 lexical presentations, using
the same two colors as 03.3.1. The transfer panel changes the entities and
wording together. It cannot isolate which changed factor causes any loss.
Red appears in the stress inputs but was never taught as an output. That
panel tests the boundary of the readout's vocabulary. It does not enter the
qualification score. Every repeated measurement shares its original owner.
The post-A retention check exercises an inactive path only.

## Matched intervention

For the prompt about the lantern in "The lantern is black and the basket
is white" the internal table of native whole-clause traces is

| Carrier | Description 0 | Description 1 |
|---|---|---|
| Lantern | a = the lantern is black | b = the lantern is white |
| Basket | c = the basket is black | d = the basket is white |

Only a and d are observed assertions. The other cells are temporary controls
inside the adapter. They do not update a fact store. All four traces use the
same position-weighted 64-D BPE encoder. A first-differing-word scaffold
supplies the identity span. A cosine-based match to question words picks the
row, with the original 0.80 floor, gap above 0.05 and uniqueness requirement.
Ambiguity falls back to the question cue.

For an addressed first row let I = (a+b-c-d)/4 and V = (a+c-b-d)/4. Then
I+V = (a-d)/2 exactly. The question term remains fixed. For the unit baseline
u, project each direction by P(x) = x - u (u dot x). Bound adds P(I+V).
Factor adds P(V) scaled to the length of P(I+V). Reversed adds its negative.
All are multiplied by 0.25 before addition and final norm preservation.
The budget constraint controls the magnitude of the signed event term.
It does not equate total query rotations. In particular the old mixed term
still affects the scalar budget. The averaged value also depends on which
two carriers are present. This is local separation within a pair.

The auditor checks the factor reconstruction and the parallelogram identity
on the logged tangent norms. It verifies matched case lists, targets, clocks,
first-event support, A acquisition, repeated cases, restoration, and that
the new arms use the same selected row as bound. It reports an incorrect
address as an outcome. It cannot authenticate a falsified log or reconstruct
unrecorded latent vectors.

## Distinguishing identity from property

For each family order the six states as A0, B1, A1, B0, A0', B1'. Primes
indicate clause reordering. The first four cells span a crossed design.
The nearest-neighbor test asks whether A1 is closer to A0 (same identity)
or B1 (same property), and likewise for B0. Both missing and tied cases
remain in the denominators. A nearest neighbor can capture one factor even
if the other is still recoverable.

We therefore also measure two cosines of differences of unit states.

- The identity axis compares A0 - B0 to A1 - B1.
- The property axis compares A0 - A1 to B0 - B1.

Both are computed from the four-by-four Gram matrix, with no learned
projection. A zero-length contrast is unavailable. Directional agreement
does not measure size or correctness of generation.

An additional descriptive analysis, outside the admission rule, uses signed
means over the same four normalized states, in that exact order.

| Component | Signs divided by four |
|---|---|
| Identity | + − + − |
| Property | + − − + |
| Interaction | + + − − |

For each sign vector w, squared length is wᵀGw. The three lengths squared
sum to the mean squared deviation from the family centroid. Report shares
of the summed energy across complete families. A family without variation
cannot define shares by itself. Axis alignment is the absolute cosine of
the identity and property means, with zero directions excluded. No assumption
of orthogonality in neural space is made. Scene assignment changes along
with the interaction, so that component can also contain context differences.
The factors describe the controlled contrasts and do not establish causal
localization of neurons. Display rounding can hide very small values.

## Three-role lookup

Repeat the 03.3.1 even and odd parity worlds on the four original families.
The two known roles compete by their minimum cosine. Score below .50 is weak.
A top-two gap at most .05 is ambiguous. Missing directions are unavailable.
There are 96 correlated lookups per cell. In an XOR completion, reversing
both known identities preserves the missing bit. The auditor splits a correct
completion into 'aligned' and 'both_flipped', then recombines them for an
independent check with the 03.3.1 replay. It now includes exchanged attributes
because the cross-entity distances are logged. Gaps .025 and .075 are
reported separately in the audit JSON for sensitivity only.

## Reproduction

Extract the four artifacts of run 52419703175 into directories named for the
seeds. Use a checkout of this PR from the repository root. No Torch import
is needed for these three commands.

    python -m unittest discover -s tests -p 'test_frontier_factor*.py'
    python -m tools.probes.frontier_factor_audit 1885/geometry.log 1886/geometry.log 1887/geometry.log 1888/geometry.log > audit.json
    python -m tools.probes.frontier_factor_tables 1885/geometry.log 1886/geometry.log 1887/geometry.log 1888/geometry.log --out reproduced

The decision tables use case.output, decisions, exact, eventless, ticks,
rank.margin, route and the corresponding A rows. The geometry tables use
geometry.layers in the upper triangle order defined by EDGES. Inspect
start.source, labels.mapping, train, acquisition, repeat, panel and end for
provenance and checks. The fixed protocol and native workflow are separate
from the auditor. Re-running on another platform can change floating point
activity, so the exact repeat claim is limited to the paired instance.
