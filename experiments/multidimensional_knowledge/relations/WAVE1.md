# Track C1 — compositional learned relation prototype (synthetic only)

## What was implemented

One stable identity address per observed entity; two independently supplied categorical sensor slots encode each identity sparsely. From actual synthetic one-step environment observations `(raw cue token sequence, start identity, end identity)`, infer a unique deterministic full-coverage bijective permutation of source slots and value mappings. No requested operator or target is passed into inference. Raw known cue sequences are identified in actual order; incomplete, overlapping or unknown cues and unregistered output identities abstain.

Separate observed source/terminal identities supervise sparse virtual role coordinates. Raw alias/context grounding is learned from observed examples, including two homonyms; learned local raw token context assigns mentions to source and terminal roles; question-role is learned from observed answers. Each selected role retrieves the observed identity from disjoint sparse role-address slots; no true role ID or answer is passed at inference. The question token sequence has an explicit boundary; this fixture does not learn how to delimit arbitrary natural-language questions.

## Actual entry-point results

Three **fixed synthetic seeds** 101,107,113; 16 identities, 24 observed relation steps per seed, 3 relation families (x shift, coordinate swap, inverse shift); 8 held-out source states per cue. The simulator oracle is external to inference. Role training uses balanced source/destination order; heldout tests mix seen marker words in unseen templates and use distinct **undirected** identity pairs, no exact text match. Grounding identities are known in both train and test. Inference-only chain composition tested without chain supervision.

| Fixed test | Learned ordered/role | Matched simple controls |
|---|---:|---|
| Unseen source×cue transition | 72/72 | exact transition table 0/72 (all abstain); same learned map with order erased 72/72 |
| Noncommutative two-step chain, both orders | 96/96 | same learned map order erased 48/96; exact table chaining 21/96 |
| Inverse round-trip | 96/96 | bag order also96/96 (inverse pair commute); exact table12/96 |
| Withheld scene/query templates and identity pairs | 704/704 | learned query-role model + mention position baseline352/704; exact scene memory0/704 |
| Grounded homonyms |18/18| exact table6/18|
| Unknown, conflicting, incomplete cue and ambiguous query |21/21 abstain| conservative controls also21/21|
| Random permutation of supplied observed coordinate geometry |0/72 heldout, 0/96 chain (all abstain)| same exact training cue/endpoint observations; zero learned maps in every seed|

**All are synthetic**, not native language comprehension or physical trajectories. Relation results are strongly conditioned on supplied structured categorical sensor slots and bijective/permutation hypothesis. Cue signatures and aliases are learned/grounded from observations, but raw words are seen in training; withheld paraphrase is recombination of learned markers, not unseen lexical semantics. No ungrounded entity is generated. This prototype does not replace P1/RFC04 native role investigations; the latter must test actual physical causal trajectories and no role-tag infusion.

## Reproduction

```
cd multidimensional-knowledge-20261229/relations
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_relation_learning.py
PYTHONDONTWRITEBYTECODE=1 python run_experiment.py
```
13/13 tests PASS (including contradictory observations, overlapping cues, missing observed coordinate even with learned map, exact sparse role addresses, unknown/ambiguous). Actual CLI 0.164 s and peak18,396 KiB in single stdlib process; second run exact output hash. Frozen proof `evidence-wave1.json` SHA b0aed6ea5cf8a845bff02a64364c5b17561f24fd37fc87132125f22beb52ed5a; `relation_learning.py` 755920d2d4e49172c003bf459ca15c1e459c9e8078072b2f51e7c1692a979973; `run_experiment.py` be384b282e801e41947519716095fde064ac8953aadc7628d5fbe941bbd263a0; `test_relation_learning.py` 044235ea6f64c57f6e03f5afb7987f20509996f50984922009d7c3ea81eb8eaf. No runtime source, owner, checkpoint, main/default or publication changes.
