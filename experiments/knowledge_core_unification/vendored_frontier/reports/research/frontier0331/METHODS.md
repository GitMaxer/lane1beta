# Reading the event test

The experiment at d109730ec178aea48caaea9f1396e96c85fa18c3 freezes the
interventions and primary gate. The audit, locality test and tensor profile
are separate, read-only follow-up analyses. They never affect native learning.

## Independent addresses

Let an identity have a unit direction x in a shared bank. One event stores a
sparse list of (role, identity reference) links, scoped by scene, event and
action. For canonical role basis vectors e, its matrix is

    M = sum_r e_r x_{id(r)}^T
    M^T e_r = x_{id(r)}

RoleSlice.project evaluates M^T w directly from the active links. Rebinding
one role creates an explicitly hypothetical slice. The input event stays
immutable. No other row or embedding is copied. A local rebind costs O(k)
for k active links, a weighted projection costs O(kd) for width d. The
identity bank uses O(Nd), the incidences use O(sum k). The reference cosine
matcher scans the selected events. This study makes no sublinear search or
speedup claim. Locality applies to changes of reference. Retraining a shared
identity vector could change every event that references it.

Run "python -m tools.probes.frontier_sparse_locality" from the repository root.
A deterministic structural test with synthetic 64-D codes uses 512 identities,
4,096 events and 18,432 links. It substitutes one reference in each of 1,024
different events. The 3,072 untouched slices retain object identity. All 3,602
unaffected roles within edited rows still reference exactly the same tuples.
There is one shared active bank. No Flat measurements enter this check.

## Physical path and counterfactual

Each parallel clause provides a key trace and a whole-clause payload trace.
That event lives only for the current prompt. There is no dictionary of colour
answers. Only the two live input clauses compete. Let b be the original
decoder query, u its unit vector, q the question trace and c1, c2 the selected
and other clause traces. Define P(t)=t-u(u dot t) and e=(c1-c2)/2.

    query    = norm(b) * unit(u + .25 P(q))
    bound    = norm(b) * unit(u + .25 P(q) + .25 P(e))
    crossed  = norm(b) * unit(u + .25 P(q) - .25 P(e))

The signed event terms have equal length. The combined residuals can have
different lengths because the terms interact. The crossed intervention
tests whether the sign of a correctly addressed contrast matters at fixed
question and words. It cannot establish that the model learned roles.
The input format and word boundaries are supplied. The first differing word
is a controlled key, with no grammatical induction. Single-pole inputs are
eligible too. A cues fall outside this frame, so retention is a no-op safety
control only, not a continual learning result.

## Separate lookup on measured states

One observation is the activity produced by a full question about an entity
in a specific context. It may encode the answer, focus, wording and many
other factors together. It is not assumed to be a pure identity. Use these
observations as codes for six values on three axes u, v, w. For each of the
four choices of three entity pairs, construct two worlds where w = u XOR v
and w = 1 XOR u XOR v, respectively. All marginal pair counts coincide.
Store base codes once. For each world hide one role and retrieve its reference
using the minimum cosine over the two available roles. The same 24 prompts
are reused many times. Specificity of the assay comes from the controlled
changes across views rather than the number of derived lookups.

Each arm has 4 axis choices x 5 layers x 3 views x 24 = 1,440 constructed
lookups. For base and clause reordering, the logged angular distances cover
both possible matches per known role. The auditor independently reconstructs
960 of the 1,440 outcomes in aggregate by enumerating the four possible
bits of the two known roles. For the property swap, the off-diagonal angles
were not logged. The other 480 checks use only the logged bins and denominators.
A missing or zero cue or required reference is explicitly missing. Correct
self-reading may coexist with a failure to transfer or speak.

## Secondary tensor diagnostic

If a world is compressed as a sum of four rank-one triple products, the
difference between the two worlds factors exactly as

    T_even - T_odd = (u0-u1) outer (v0-v1) outer (w0-w1)

Here u0, u1, etc. denote unit directions. The normalized Frobenius norm is
the product over axes of sqrt(cosine_distance / 2). We compute it without
materializing a dense 3-way array. One identical pair can erase the whole
contrast in the compressed representation. This is a geometric diagnostic,
not a new pathway in the brain. We report unobserved values separately and
never substitute zero for absent physical events.

## Reproduction

Download geometry.log from each artifact of run 52412845415. Run

    python -m tools.probes.frontier_sparse_audit 1885/geometry.log 1886/geometry.log
    python -m unittest discover -s tests -p 'test_frontier_sparse*.py'

The auditor enforces counts, owner and source receipts, role controls, raw
decisions with EOS, observed support, contrast arithmetic, template identity,
parity replay and paired admission. It cannot prove the authenticity of
self-reported traces or recover missing raw vectors. Use the linked native
workflow as the source of the measurements.
