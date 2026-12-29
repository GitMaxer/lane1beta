# Exploratory extension · Factorized role space

This follow-up was designed after observing the main and exposure studies.
It cannot change the earlier decision. This is a new task with structured
stimuli and a prompt-local retrieval aid. Report unaided speech separately.
No change to the production runtime.

[Results](RESULTS.md) · [Per-instance tables and ledgers](ROLE_MEASUREMENTS.md)

## Fixed before the extension run

Use four fresh seeds 1899–1902. Teach John, Mark, Paul, black, white, red,
book, ball and bag by the balanced interleaved schedule, 18 presentations
per word. Only isolated repetitions are taught. The prompt scaffold supplies
three role positions (person, color, object), three rows, and a requested
role. Recognize query words by their native codes. Each scene is read in
all six directions. Use three cue values and two assignments. Every cue
has two possible requests in each scene, and every specific request
changes its answer between assignments. Count 36 free answers, 18
reciprocal pairs, 18 assignment pairs and 18 same-cue request pairs per
arm and owner. No selected answer ID is supplied to the decoder.

## Mechanism

Maintain the factors of an event tensor. Each fact is the outer product
of its role vectors. Keep the factors, never allocate the dense tensor.
A cue in any known role contributes a positive similarity kernel to each
row. Multiply contributions for a conjunction, normalize the row weights,
then sum destination-role vectors with those weights. Require a consistent
candidate at or above .80 in every cue role and a lead over the next row greater
than .05 in average cosine. Ambiguity, weak support or invalid inputs
leave the native route intact. The implementation uses 64-dimensional
native token traces and a supplied schema. It does not infer a parser.

Record the unmodified decoder query from each of the nine template-zero
lexical inputs. Learn an affine ridge map from the nine input slot codes
to those pre-speech query directions, with a centered dual fit and fixed
ridge .05. No ranks, winners, output embeddings, response labels, silence
flags or held-out probes enter the fit. This input calibration has seen
the lexical identities. It tests recombination with a familiar lexicon
and can approximate replay of a lexical query. It does not test unseen
word learning.

| Arm | First query | Later queries |
|---|---|---|
| stock | native | native |
| direct | contracted slot code | same |
| aligned | calibrated code | direct |
| context | calibrated code rotated 20° toward question residual | direct |
| swap | calibrated code for the other non-cue role | that role's direct code |

The question residual removes the span of current slot and role vectors
by SVD, then the aligned content direction. Preserve query magnitude.
The swap intervention intentionally sends another role while keeping the
row and cue. Score against the original request. Separately count exact
outputs for the swapped destination.

## Controls and decision

For the first four arms add six order changes, three addressed silence
requests, three two-word responses, three two-cue conjunctions where
neither cue alone determines the row and three unscored ambiguous controls.
Require stock parity on the latter. Repeat one relational case per arm and
the withheld lexical probes after the panel. Keep full vocabulary, native
winner and clock verification, and the same three-decision limit as the
main experiment. Count absent events separately from observed stops.

All owners are reported. Lexical qualification requires 18/18 before
evaluation. A narrow transfer success requires at least two qualified
owners and, on each such owner, more exact answers and reciprocal pairs
for aligned than stock and direct, more exact answers than swap, at least
one successful same-cue request pair per cue role and safe ambiguity
fallback. Context is tested separately. Require no lost correct aligned
answers and at least one matched triple per qualified owner with word,
silence and two-word responses all exact before claiming instruction
sensitivity. These tests confer no installation authority.

## Implementation and limits

[Design at launch](https://github.com/GitMaxer/lane1beta/blob/cfb530cf4fa26a71291c14be9b1b5a8472cd58bf/reports/research/frontier0334/ROLE_SPACE.md)
· [Native jobs](https://github.com/GitMaxer/lane1beta/actions/runs/52540519574)
· [Planner](../../../tools/probes/frontier_role_space.py)
· [Instrument](../../../tools/probes/frontier_role_space_native.py)
· [Synthetic scaling](SCALE.md)

### Geometry

For event e and role r, let x(e,r) be the unit trace over native token
vectors. Keep the factors of the conceptual event tensor

    T = sum over e of x(e,1) ⊗ ... ⊗ x(e,R).

A read uses a similarity kernel on a subset of the factors. This differs
from a literal multilinear contraction with signed inner products. Let
s(e,r) be the cosine between cue r and its corresponding factor. Require
at least .80 in every cued role. For the best eligible row require its
average similarity to exceed the best remaining average by more than .05.
Reject the selection if this separation is unavailable. For accepted
queries compute a weighted destination code using **all rows**.

    weight(e) = softmax over rows of 10 × sum over cues of s(e,r)
    direct = unit(sum over e of weight(e) x(e,destination))

There is no selection of a token ID. Direct can be extremely close to a
single vector of a word in the scene. The native speaker must still emit
the surface and terminate. The array stores N × R × 64 binary64 entries.
Each lookup scans N rows. The kernel supports 2–64 roles and up to 1,024
rows per instance. The supplied language scaffold accepts 2–16 aligned
clauses of the form “person holds the color object” and recognizes
explicit role words. The native measurements use three clauses. This is
a disposable representation built from the current prompt, with no
persistent addition to the organism's vocabulary or runtime memory.

In the first world the rows are John/black/book, Mark/white/ball and
Paul/red/bag. In the second the colors shift one way and the objects
the other. Every directed cue and requested role therefore has two
different correct answers. Assignment pairs match the **same cue word**
across the changed rows. Request pairs match a single cue within a world
while changing its requested role. Reciprocal pairs interchange cue and
role within the same fact. Only exact words followed by observed EOS
count. For conjunctions, the desired row shares each individual cue
with another row, leaving exactly one valid intersection.

### Lexical calibration and instruction residual

Let X be the matrix of nine centered unit slot codes. Let Y contain the
centered unit decoder queries observed before speech on the nine seen
lexical inputs. With means x0 and y0, a contracted vector v maps to

    aligned = unit(y0 + (v − x0) Xᵀ (X Xᵀ + .05 I)⁻¹ Y).

The code solves the nine-dimensional linear system without explicitly
forming an inverse. The centered update has rank at most eight. Every
slot is in the calibration vocabulary. Template two and all relations
remain outside the fit. There is no selection by lexical success. Small
reconstruction errors on the nine fitted points are in-sample measures.
The intervention can retrieve something very close to a known pre-speech
activation. It cannot establish that the unmodified model can perform
this computation unaided.

For context, SVD gives the span of the scene and role-name codes. Remove
that span from the whole question trace, then remove the projection on
aligned. A 20° rotation toward the normalized remainder preserves norm
and separates the question component from the delivered content axis.
The second projection can reintroduce a component in the original span.
Compare free responses to ordinary, silent and two-word requests for the
same cue. Distinct query hashes or read hashes are a diagnostic of change,
not evidence of instruction following. The output must match all three
requests for a successful triple.

### Reproduce

Extract each geometry.log under its seed directory. From a repository
checkout with Python 3.11 and NumPy, run the following in Bash.

    python -m tools.probes.frontier_role_space_audit {1899..1902}/geometry.log --out reproduced > roles.json
    python -m tools.probes.frontier_role_space_chart reproduced
    python -m tools.probes.frontier_role_space_scale --out reproduced/SCALE.md

The first command requires 295 FRONTIER0334 records per seed, including
279 response rows, six training receipts and five verification repeats.
Read response.route.source, target, used, row, gap, support, context_norm
and cosine where present. Here route.gap measures separation between rows.
It is unrelated to the earlier logit gap. No two-alternative logit gap is
defined for these three-way prompts. The extra route_json field in the
CSV preserves those route details. The other fields follow [Methods](METHODS.md).
The native monitor and public BPE assets match the first study. The
synthetic test uses independent random inputs and is reported separately.
