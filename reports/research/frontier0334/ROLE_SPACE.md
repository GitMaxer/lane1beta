# Exploratory extension · Factorized role space

This follow-up was designed after observing the main and exposure studies.
It cannot change the earlier decision. This is a new task with structured
stimuli and a prompt-local retrieval aid. Report unaided speech separately.
No change to the production runtime.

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
candidate over .80 in every cue role and a lead over the next row greater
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
