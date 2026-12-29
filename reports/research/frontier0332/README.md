# Frontier 03.3.2 · Identity–Attribute Factorization

[Results and decision](RESULTS.md) · [Measured panels and free responses](MEASUREMENTS.md)
· [Methods and reproduction](METHODS.md) · [Clause-order comparison](reorders.csv)
· [Original protocol](https://github.com/GitMaxer/lane1beta/blob/75446e485f037439be80b721b306da327bf6a045/reports/research/frontier0332/README.md)

## Locked design

Research only, stacked on 03.3.1 at 5f1a1c458986f88839b5c3687e11504782d3a3d0.
Run fresh native Flat 4×256 coincidence owners on separate hosted CPU runners,
one thread per job, 3.5 GiB and 2,400 s guard. Same runtime, full 50,257
outputs, original capture, recovery, rollback and three 12-presentation A waves.
Four fixed seeds 1885 through 1888. 1885 and 1886 are prior owners by seed.
1886 is an expected acquisition failure. 1887 and 1888 are new. Include
every seed regardless of qualification. No stored checkpoint or GPU.

## Intervention

Use the identical controlled role boundaries and question-to-key routing of
03.3.1. From two parallel input clauses build four whole-clause traces by
substituting only the first differing word, the entity. With addressed entity
first and its observed description first, call the grid a, b / c, d. Store
the identity key separately from its carrier-averaged value (a+c)/2.
The old contrast (a-d)/2 is the sum of an identity term (a+b-c-d)/4 and a
value term (a+c-b-d)/4. Check reconstruction. At the native decoder query,
hold the question term fixed and replace the old event term by the projected
value term, matching the old event's tangent length. Keep gain .25, preserve
query norm and do not amplify a projected value of length <= .02. Weak
values revert to question only. Unsupported frames stay native. Combined
residual lengths can vary because the question interacts with the event.

Compare stock, query, bound (unchanged 03.3.1), factor and reversed (negative
factor) within an owner. Check the original upstream state, actual delivered
vector, clock, vocabulary and owner restoration. No answer IDs, color-only
embeddings, masks, training labels or logits are used by the adapter. The
scaffold includes the descriptions and assumes parallel clauses. This tests
a controlled compositional mechanism, without automatic role induction.

## Primary endpoint

Exact free singleton plus native EOS with no absent decisions. Report each
owner separately. The primary panel has the original 24 cases and 12 new
cases with new entities and new wording, using only the two taught colors.
Also report 12 separate stress cases on the new frames with red, absent from
A. Include both the six red targets and the six familiar targets. No pooling
of the stress panel into the primary comparison. Two repeats per arm.
Measure gains and losses vs each control, event support and paired first-token
target margins. Reordering here means clause order only.

Qualify A before intervention using 8/8 post-training answers including at
least one new held-out hit. Recheck all A controls with the factor arm inactive.
Advancement requires at least two A-qualified owners including one new seed.
On every qualified owner require exact retention, 36/36 first events in
factor, strict improvement over all four controls on primary, no losses vs
stock, query or bound, and at least one complete new six-case family.
A result cannot authorize installation. The known failures remain visible.

## Separate representation endpoint

Use all 15 cosine distances among base A, B, exchanged A, B, reordered A, B
per family and layer. Preserve missingness. First check whether explicit keys
stay fixed across assignment and explicit values stay fixed across carriers.
Then test raw prompt, prepared query, decoder query, Mesh input, L5 and
physical read separately. For exchanged prompts compare nearest base identity
vs nearest base property, which predict opposite neighbors. Replay the 03.3.1
three-role diagnostic on the four original families with all off-diagonals,
a cosine floor of .50 and gap strictly above .05. Count ambiguity separately.
Also measure agreement of identity contrast directions across properties and
property directions across identities. Only downstream layers reflect activity
after intervention. Explicit key invariance is a structural control, not
evidence of neural invariance. Derived lookups reuse observations.

The native workflow is frontier0332-native.yml. The source of measurements
is each artifact's geometry.log with prefix FRONTIER0332. Raw vectors stay
inside the native process. The independent audit and report follow the run.
