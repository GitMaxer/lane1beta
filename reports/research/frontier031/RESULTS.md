# Frontier 03.1 — verified native results

## Evidence identity and qualification

- [Successful Actions run 52398206887](https://github.com/GitMaxer/lane1beta/actions/runs/52398206887), [job 162079676318](https://github.com/GitMaxer/lane1beta/actions/runs/52398206887/job/162079676318), [aggregate artifact 18094076240](https://github.com/GitMaxer/lane1beta/actions/runs/52398206887/artifacts/18094076240).
- Experiment commit `e61d96b5842a616c1929f6bc96ddf4cd29ef73eb`; native source pinned to main `7a30b5f6a17fd754ae465d53cf2972f32e7eccf7` by actual successful `git diff --exit-code <pinned-main> HEAD -- ziwago`, no tracked source dirt. Runtime digest `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. The inherited source-identity helper also prints historical reference_main `fe508f8b...`; that field is not the actual 03.1 baseline (pinned independently in workflow).
- Both GPT-2 BPE asset SHA-256 checks passed; 51 combined geometry/native/role-alignment contracts passed in Actions. Genuine 32-ID native seam passed, 4.07 s and 446.0 MiB peak. Full 50,257-ID native run finished in 343.45 s, 798.7 MiB peak, exit 0.
- Independent auditor committed before full run ended (`947a240cb95a4780284979ac8a1987c9d75da3c3`); 24/24 stdlib geometry + aggregate audit tests passed locally. The auditor subsequently passed on retrieved native job logs, verifying 64 primary cases, 44 pair comparisons, 8 exact same-owner repeats, 4 panels, 32 mode and 32 state comparisons, 16 acquisition controls, actual physical tick/suffix, exact restore and match counts. Audit result is stored as `audit.json`. To reproduce, run `PYTHONPATH=. python -m tools.probes.frontier_geometry_audit job.log` on combined job log (fixture + full).
- Three waves x 12 presentations, 120 physical ticks each, actual Mesh updates 24/22/23 and dendritic 24/24/24. A exact+EOS gate 8/8; all 4 heldout newly exact. Fresh A was not established; post-A is legitimately acquired A, not a loaded checkpoint. Seed 1885, genuine 4x256 Flat, one CPU thread.
- All 64 first physical decodes eventful. No eventless decisions in primary cases. Total actual generation ticks in the 16 primary calls per panel: 64/64/160/166 respectively (excludes repeats, acquisition controls and training). All eight repeats exact, all four owner states restored. No installation, no production default change, no private masters, no GPU checkpoint.

## Main outcome

| Panel | First correct / exact+EOS | First eventful | Strict matched ordering, decoder read | Exact different-target decoder read collision |
|---|---:|---:|---:|---:|
| fresh/native | 0/16 | 16/16 | 1/5 | 0/7 |
| fresh/consistent | 0/16 | 16/16 | 1/5 | 0/7 |
| post_A/native | 7/16 | 16/16 | 1/5 | 2/7 |
| post_A/consistent | 7/16 | 16/16 | 0/5 | 2/7 |

The exact correct post-A cases in both modes are four lexical probes plus role.base, role.para and near.base. All 16 raw decisions match across modes after A presentations; six multi-pole inputs bypass the ordered-residual path, while ten one-pole inputs have different prepared/physical representations without changing free responses. All four name probes and both negation probes return the acquired 'white' token + EOS; each of four role probes and two near-name probes returns 'black' + EOS. These were **not** taught name/negation roles, so the pattern is a post-A extrapolation/bias observation, not proof of forgetting previously acquired relations.

### Pair geometry

Actual first eventful physical decoder features, relative L2 distance (all measured; zero is exact equality, not absent read):

| Pair | Expected | Fresh native | Fresh consistent | Post-A native | Post-A consistent |
|---|---|---:|---:|---:|---:|
| lex_color | different | 0.47452 | 0.49812 | 0.62296 | 0.30193 |
| lex_black_para | same | 0.68267 | 1.05218 | 0 | 0.32034 |
| lex_white_para | same | 0.85204 | 1.06680 | 0 | 0.30572 |
| role_assignment | different | 0.03980 | 0.30560 | 0.03017 | 0.03017 |
| role_question | different | 0.53220 | 0.48808 | 0 | 0 |
| role_paraphrase | same | 0.05342 | 0.37029 | 0.03017 | 0.03017 |
| name_assignment | different | 0.03737 | 0.46613 | 0.02585 | 0.25455 |
| name_recipient | different | 0.23407 | 0.28754 | 0.09768 | 0.14393 |
| name_paraphrase | same | 0.34917 | 0.95009 | 0.14405 | 0.64406 |
| near_identity | different | 0.25366 | 0.34556 | 0 | 0 |
| negation | different | 0.45898 | 0.91705 | 0.13359 | 0.41516 |

Actual layer medians, same-target semantic-equivalent / different-target contrasts, supports 4/4 and 7/7 respectively for every cell:

| Layer | Fresh native | Fresh consistent | Post-A native | Post-A consistent |
|---|---:|---:|---:|---:|
| raw_prompt | 0.59982 / 0.31818 | 0.59982 / 0.31818 | 0.59982 / 0.31818 | 0.59982 / 0.31818 |
| prepared_query | 0.61462 / 0.30406 | 1.09023 / 0.42025 | 0.20424 / 0.30406 | 0.93661 / 0.42078 |
| decoder_query | 0.61462 / 0.30406 | 1.09023 / 0.42025 | 0 / 0.03720 | 0.93661 / 0.30632 |
| presented_mesh_input | 0.61462 / 0.30406 | 1.09516 / 0.42581 | 0 / 0.03040 | 0.38918 / 0.19320 |
| l5 | 0.05697 / 0.05868 | 0.16027 / 0.06994 | 0.00007 / 0.00131 | 0.15927 / 0.00238 |
| decoder_read | 0.51592 / 0.25366 | 1.00114 / 0.46613 | 0.01508 / 0.03017 | 0.31303 / 0.14393 |

The lexical pair alone achieves positive opposing target margins after A (native min 1.43336, consistent min 0.27902). The native lexical paraphrases become exact identical reads and correct answers: beneficial learned invariance. The same training also induces *wrong* invariance on two counterfactual contrasts. Three different-target native decoder-query collisions after A in each mode (role_assignment, role_question, near_identity), versus none in fresh; two persist as exact actual decoder reads (role_question and near_identity) in both modes.

### Two exact opposing-target physical collisions

1. **role_question**: same statement, different queried entity. Raw prompt relative L2 0.5412576; fresh/native actual decoder read 0.5322001. After A both select ordered CA3 indices [0,1] and both prepared queries, decoder queries, Mesh inputs, L5, normalized event-route DTW and decoder reads exactly coincide. Both actually produce 'black' + EOS (correct for lantern, wrong for basket). Eventful, relative/absolute read distance 0, opposing margin necessary ceiling 0, margins +1.30407964/-1.30407964. Both modes show precisely the same.
2. **near_identity**: John vs Jon queried within same statement. Raw prompt relative L2 0.2224731; fresh/native read 0.2536594. After A CA3 indices [3,2] in both, prepared query and all observed downstream numerical features exactly coincide, eventful. Both return 'black' + EOS, opposing ceiling 0, margins +0.39228171/-0.39228171. Both modes show precisely the same. These are deterministic first-decision representational collisions, not missing spikes or poor full-vocabulary rank alone. A frozen readout cannot make both correct using only these feature vectors without input-specific information somewhere else.

### Role assignment: localization and loss of pole order

The BPE multisets are exactly equal for role_assignment (swapped color assignments) and name_assignment (swapped participants), but ordered IDs differ. Derived unordered SDR bag references are equal by construction, while the actual raw prompt distances retain small distinctions 0.04507287 and 0.03295827 respectively. For role_assignment after A, CA3 selects [0,1] vs [1,0] and prepared query distance 0.5628; the decoder query and presented Mesh input are exactly equal. L5 and actual eventful read remain distinguishable (0.1975 and 0.03017). The actual read's opposing margin minimum is -1.2977763; both produce black. The source `_decoder_query` in flat.py L2462-2468 normalizes and sums a set/list of unit poles; it is mathematically invariant to permutation, so this is a targeted candidate seam. The observation establishes the collision at these observed layers but not an isolated causal ablation of all concurrent preparation paths, and does not imply all information in the organism is lost.

For the other exact collisions, equality already exists at the returned prepared query: simply changing the final sum cannot by itself repair those observed collisions if no distinguishing input reaches it. Preserve raw query and an entity-role or question-address trace; specifically test selection, pooling and presentation independently.

### Existing ordered-residual mode is not a promotion candidate

Fresh single-pole role_assignment read distance changed from 0.03980 to 0.30560 and name_assignment from 0.03737 to 0.46613. However equivalent role paraphrase distance also increased 0.05342 -> 0.37029 and equivalent active/passive name paraphrase 0.34917 -> 0.95009. Larger separation alone is not semantics. Post-A name-assignment 0.02585 -> 0.25455, but its paraphrase 0.14405 -> 0.64406; ordered mode had 0/5 strict matched orderings after A and no behavioral gain (7/16 both). Multi-pole cases use native fallback by source design (`_prepare_language_query`, L2513). Their exact mode deltas are 0, including both exact collisions. Do not treat ordered residual as universally applied, or promote it because of enlarged distances.

### Trajectory observation

Normalized route DTW median / max (11 comparisons per panel): fresh native 0.00017053 / 0.49988750; fresh consistent 0.00098145 / 0.50027177; post-A native 0.00000833 / 0.00132753; post-A consistent 0.00080156 / 0.00392325. The two exact opposing collisions have route DTW 0. This supports investigating trajectory diversity and role-specific routing but is only a comparison of normalized zone-weight paths, not a comparison of full recurrent causal state or proof of thought equivalence.

## Decision and next research gate

**Retain research only; no candidate promoted.** Data support false invariance/representation collapse in this constrained native state following A, warranting a targeted Frontier 03.2 (Role-indexed / Query-preserving Geometry) investigation before a new tokenizer or blanket neuromodulation change.

- First isolate current commutative multi-pole decoder aggregation and already-identical prepared queries with same-owner frozen comparisons, rank/collision metrics and repeat exactness. Separate control for query preparation and physical routing, not a concurrent training change.
- Test prompt-dependent role/query traces that retain party identity, predicate direction, queried entity, occurrence and polarity. Same BPE and existing CA3 memory first; no answers or benchmark-specific name rules on inference. A multi-channel or residual representation should preserve useful lexical invariance alongside role separation without assuming larger distance is better.
- Require distinct eventful reads and positive opposing margin feasibility for the two previously exact collisions, matched paraphrase-vs-difference orderings, retention of A all 8 exact, unchanged full vocabulary/free selection, same-owner exact rollback. Qualify new learned relational fixtures separately; test independent seeds and heldout entities/relations before any GPU trial.
- Specialized tokenization and bounded neuromodulatory routing are still plausible research directions, but these results already identify an observed downstream bottleneck with distinct actual raw sensory vectors.

Limitations: one seed; only 16 controlled English prompts, four equivalent and seven different pairs, five matched contrasts sharing anchors; 4x256 fresh/post-A, only four learned train prompts; no private or long-trained checkpoint, no GPU, no causal ablation of encoder/CA3/pooling components. Current A learning differs from the earlier runtime only via actual pinned revision qualification, not an asserted cross-version identity. Confidence applies to this native experiment, **not all Ziwago states** or a general learned semantic manifold. Zero distance here means exact equality of the observed numerical vector at a specified layer, not a claim that the entire nervous system stores no distinction.

Evidence replay: checkout the exact experiment commit and run the original workflow, or fetch the pinned main object if testing the later report/audit branch head with a shallow checkout. The report/audit commits are documentation + independent audit only and do not rerun or alter the original experiment. 

