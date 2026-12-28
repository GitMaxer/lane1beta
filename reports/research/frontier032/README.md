# Frontier 03.2 — Role-Indexed Representation Geometry (research only)

## Evidence and source boundary

[03.1 verified geometry](../frontier031/RESULTS.md): within the acquired-A
native owner, two different-target pairs (role_question, near_identity)
shared exact eventful decoder reads; role_assignment selected chronological
poles [0,1] vs [1,0] but shared its decoder query. Existing consistent mode
fell back on multipole cases and gave no raw free-response gain.

03.2 is a stacked draft research branch based on 03.1 evidence revision
`015670826fe85de6050e5c122c06d17278679bc3`, not an installation in main.
Runtime strictly equals pinned main `7a30b5f6a17fd754ae465d53cf2972f32e7eccf7`;
byte-identical 03.1 observation path is reused (verified Git blob).
No private weights, master, external LLM, learned answer decoder or targets
passed to intervention. The probes alter in-memory *query transport* only
within native read-only evaluation transactions and remove hooks afterward.
The proper distinction is an intervention at a causal seam, not a fully
implemented semantic role-filler or entity classifier.

## Fixed candidate arms

For multipole requests only, let `b` be the native aggregate and `u=b/||b||`.
The normalized position moment `O` is a signed sum of the actual unit CA3
poles, with chronological coefficients from +1 to -1 divided by the absolute
coefficient sum. For two poles it equals `(unit(p0)-unit(p1))/2`.
Unlike native commutative averaging it changes sign under the swap. Chrono-
logical role indices are NOT grammatical role labels or entity resolution.

`Q` is a unit position-weighted mean of existing native 64-dimensional BPE
vectors from the final explicit interrogative sentence (generic punctuation
boundary and terminal '?' only; no lexical / name rules, no target IDs,
no semantic annotations, all BPE sites included). No new physical clock tick
or temporal transmitter call is introduced to construct this trace.

Each term `t` is projected tangentially to the base unit vector:
`T_u(t)=t-u*(u·t)`. Apply fixed gain 0.25 per term (not a tuned sweep),
`b' = ||b|| * unit(u + 0.25*sum(T_u(term)))`. Individual perturbations are
bounded, preserve base norm, and never amplify a vanishing tangent. Combined
residual norm <=0.5; for a single term <=0.25. When absent or parallel, exact
no-op is retained, no synthetic event or score. One-pole inputs are exact
no-ops in every arm; the study does not claim to cure single-pole role issues.

| Arm | Native selection | Preparation | Decoder aggregation |
|---|---|---|---|
| stock | native | native | native |
| order | same native poles | native | + O |
| query | same native poles | native | + Q if available |
| joint | same native poles | native | + O and Q if available |
| early_query | same native selected indices/vectors | + Q separately to each selected pole before actual native prep ticks | native aggregation of perturbed poles |

Early vs late are separate physical pathways, not a claim of angle equivalence.
The intervention explicitly does **not** retrain or change initial CA3 selection;
actual selected pole vectors/indices and raw prompt must match stock across
arms. Late arms must preserve the prepared query exactly. Real first decoder
must receive the actual chosen aggregate, not a telemetry-only change. Actual
full vocabulary, physical event availability, native receipt checks, raw
argmax/selected IDs, physical ticks and exact rollback are enforced. For the
unchanged routes, raw full capture must equal stock. No post-logit edits.

## Predeclared cases and controls

Primary seed 1885, same 16 English prompts / 11 pair contrasts (4 same, 7
different) and 5 matched anchor contrasts as 03.1. Independent seed 1886:
original six multipole-focused role/near-name queries plus six new prompts
with heldout objects (violin, teapot) and names (Mark, Marc). Eight contrasts
and four matched anchor contrasts. Same actual four lexical A lessons and
three 12-presentation waves, full native spiking/dendritic/hippocampal training;
no role/negation lesson, no extra candidate training. Before A, measure stock
A eight cases; after A, measure all A eight (train + heldout) independently
in EACH arm. A qualification requires 8/8 exact+EOS and at least one newly
exact heldout relative to fresh. No conditional case substitution or reseed.
All five arms tested on each separate owner (primary 80 free probes +10 exact
repeats and 48 A controls, secondary 60 +10 and 48 A controls). A controls use
original max-three decision budget, geometry max-two; same budgets across
arms, greedy beam=1/branch=1, native route, fast adaptation released, bounded
recovery extra window cap 1, all actual 50,257 mesh IDs. No candidate installed.

Record every raw response, eventless availability, exact collision, relative
L2/cosine, stage medians with denominators, actual normalized zone-routing DTW,
paired opposing fixed-column margin and rank. Verify original physical
collisions on primary before interpreting new geometry. Nonzero distance is
not behavior. The predeclared *local gate* requires qualified A, A 8/8 in that
arm, no original correct case regresses, all first events, improvement over
stock in strict matched ordering, and for **each** focus pair (primary two;
validation original two plus two heldout) observed relative read separation
>=0.05, strictly positive actual opposing target-column margins and both
free answers exact+EOS. The 0.05 is a conservative heuristic local threshold,
not a demonstrated universal semantic scale. A positive geometry-only result
cannot pass. Cross-seed candidate must pass both and primary must reproduce
03.1's two actual exact collisions before any further integration study; even
that does NOT authorize install, training or promotion. Negative results
remain first-class, including incomplete qualification or absent events.

## Execution

```
PYTHONPATH=. python -m unittest discover -s tests -p test_frontier_role_index_contract.py
PYTHONPATH=tests:. python -m tools.probes.frontier_role_index_native --fixture
python -m tools.probes.frontier_role_index_native --assets /disposable/assets --label primary
python -m tools.probes.frontier_role_index_native --assets /disposable/assets --label validation
```

Guarded isolated CPU GitHub Actions matrix, one process/CPU thread per
independent hosted runner, peak RSS <=3.5 GiB and full wall cap 1500 s each,
fixture cap 180 s. Not the user's GPU/Windows machine; limited_run and storage
contracts unchanged. Stand-in 32-ID native seam qualifies the hook/rollback,
not public BPE or semantics; report native multipole admission (no fabricated
poles if the tiny fixture retrieves only one). Two seeds, same small shape,
short lexical curriculum, controlled English probes only; no learned
relational fixture or GPU/native private-checkpoint generalization claim.
