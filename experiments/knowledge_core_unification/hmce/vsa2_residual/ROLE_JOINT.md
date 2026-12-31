# Joint Wave15 — learned source orientation → semantic role blocks → relation M

This is a joint **detached native sensory input** qualification with the
ZANO role-orientation contributor. Exact producer interface source SHA256
abc90b292f238b892bf15f5270d81783495d8e5c4bb12b5a6114f325d15503c3.
Runtime uses actual disposable 2×128 Flat CPU owners, original BPE/VSA
assets, seeds 8311/8317, no native physical training, Mesh, dendrite,
decoder or language generation. All native chemistry/cortex clocks 0→0.

## Interface and protocol

The producer learns a pair-supervised spectral 24D context orientation.
Absolute actor identity does not follow from pair parity alone: twelve
external actor-slot anchor groups independently resolve sign or refuse.
The producer is calibrated on 24 known source groups +12 unknown groups.
Two equal-dose calibration arms: restricted typed transfer domain with
distinct-marker unknowns, and an open-scope stress including same-marker
unknowns. Neither model receives target clause, target identity, gold
role or desired relation at source inference.

Per seed 24 paired source groups (288 paired rows), 216 unique lexical
IDs across model fit/anchors/both calibration arms, independently
excluded from all 720 lexical IDs in the operator/held fixture. Same
operator fixture compared across two seeds and both producer scopes.
Authored single-token source mention positions are supplied; they are not
a learned span parser. The restricted-domain relation scope is supplied by
the experiment—not automatically recognized by the last-token producer.

A same-call adapter binds producer/anchor digests and raw token numerical
receipt to the source candidate. An uncertain orientation yields no role
vector. The explicit new schema `hmce2.semantic-role-slots.v1` is separate
from prior positional/ordered-span schemas. Its first two blocks are
actor and patient (not grammatical mention order), with two source context
blocks. The accepted learned actor-slot candidate alone arranges the
source; gold slots are used only in paired operator supervision and
independent target evaluation. The learned complete-copy swap assignment
is [1,0,2,3], whereas the semantic-role-preserving voice paraphrase
assignment is [0,1,-1,-1]. Partial M fills the remaining context slots
only from current source-context-qualified evidence. The two-hop
intermediate is inferred, never a new witnessed fact.

Operator basis fit/selection/M fit/M validation=16/12/8/6 per each of two
known templates. Held=12 per each of four template contexts: active
handed/note, recipient-first received/parcel, unseen sent/letter, unseen
passive given/card/by. Each seed has 48 swap, 48 paraphrase and 48
two-hop queries. Additional structural-unknown (24) and same-marker
outside-domain (24) source panels are never fed into M. Per model arm
and seed 4,696 actual native token observations, 43,008 normal temporal
codec events. Source/producer/BPE hashes included in the result.

## Primary results (no seed reselection)

| Restricted externally qualified domain | 8311 correct / wrong / refused | 8317 |
|---|---:|---:|
| Learned source orientations (one-hop held) | 96 / 0 / 0 | 0 / 0 / 96 |
| Swap downstream | 48 / 0 / 0 | 0 / 0 / 48 |
| Voice downstream | 24 / 0 / 24 | 0 / 0 / 48 |
| Swap→voice composition | 24 / 0 / 24 | 0 / 0 / 48 |

All correct downstream vectors exactly match separately encoded gold
target semantic-role blocks (tolerance 1e-8). Seed 8311's partial M
correctly refuses the 24 unseen-context paraphrases and the corresponding
24 compositions. Gold-source controls for both seeds reproduce swap
48/48, voice 24/24 known +24 unknown refusals, composition 24/24 known +24
unknown refusals. Thus failure is not caused by the downstream block
operator in these fixtures.

Seed 8317 is a substantive producer failure: its paired spectral model
assigns last-context "to" signed score +.6542 (external actor-slot 0) and
"from" −.8582 (actor-slot 1), both implying positive slot0. But "by"
+.013646 with observed actor-slot1 implies positive slot1. The twelve
anchor groups split 8 vs4. Absolute sign anchoring correctly refuses
the entire model, without choosing a majority or dropping a context.
All held candidate requests are then withheld and recorded. Seed 8311
all twelve sign-anchor votes agree. Do not silently average over the
failed seed or interpret this as autonomous role discovery.

**Scope control:** on seed 8311, restricted calibration admits all 24
known groups and rejects 24 structural-unknown conjunction queries. Yet
same-marker actor-first contexts outside the supplied transfer predicate
scope (kept secret from / spoke to / stood by) are 8 correct, 16 wrong,
0 refused. They are never applied to the relation operator. Open-scope
calibration with same-marker unknowns switches the gate off (coverage
0; all held refused). Seed 8317 already failed anchoring in both arms.
This is the key limitation: last-context-token geometry can be identical
despite different meanings. External predicate/context qualification
is a condition of the successful result, not a feature learned by the
orientation model. Domain labels must become source-qualified through
Stream A before general serving; otherwise retain alternatives or abstain.

## Reproduction and limits

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.hmce.vsa2_residual.role_joint_benchmark --root . --assets /path/to/asset_root --seeds 8311 8317
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_residual.test_role_block_bridge
```

All prior three block tests, separate span schema test, and the new role
bridge contract passed 5/5, including mismatch between producer/anchor/
input pins, invalid orientation and uncertain orientation refusal.
The two-seed native joint benchmark completed with both producer failures
reported fail-closed. No factual authorization, autonomous role/NER
acquisition, general semantic transfer, native physiology, or language
generation claim. The result qualifies only the narrow supplied-scope
source-interface hypothesis on one of two seeds. Stage 5/6 remain gated.
