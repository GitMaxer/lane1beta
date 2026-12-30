# HMCE2 Wave 1 — Evidence-conditioned Typed Perception

Date: 2026-12-30. Base `multidimensional` at
`e6b2d20d6ff68846b574e15449f482e994f4e1d4`. Work only on
`multidemensionalHMCE2`. No native activation or change to UKC ownership,
BPE vocabulary, Flat, Cortex, CA3, Mesh, SLL, trainers or main.

## Research thesis

A coordinate does not have to be solely a scalar direction. Its **type** may
determine which local geometry, metric, contextual role and plasticity law
are appropriate. Classification must happen before geometry can influence
downstream routing. However, a category is not an identity and its predicted
presence is not observed truth. In UKC, opaque source-bound anchors and
independently witnessed relational occurrences are the existing authority.

This is the complementary front-end to parallel HMCE Atlas research
(`research/hmce-typed-atlas-20261230`, commit
`ba94d96c1f06011e464bf6939a76c1fd04eea77b`, `experiments/hmce/REPORT_RU.md`).
That work evaluates typed geometric allocation, storage, bridges and native
negative controls; HMCE2 studies acquisition of category proposals from
incoming source bytes. We do not import or alter its branch, imply its
independent results are our own, or make a competing identity registry.

## Executable architecture

- **64 categorical channels, 8 × 8**: topology, semantic role, semiotics,
  epistemic status, time, provenance origin, scale, pragmatic function.
  User-supplied ontology B translated to stable schema IDs. Simultaneous
  categories in one block are allowed; no forced one-hot or softmax.
- **64 orthogonal parameter field names** from ontology A are separately
  declared, not encoded as fabricated numerical observations. Full typed A
  value handling is a future link to the parallel source-qualified atlas.
- Each label channel constructs a local contrastive chart from supervised,
  explicitly annotated source observations. Input features: Unicode words,
  within-word character trigrams and ordered word bigrams. Fit-only IDF
  weights; similarity requires two caller-declared independent groups on
  each side; unseen features reduce matching support rather than disappearing
  in normalization. No answer token IDs, external models, LLM or hardcoded
  mapping from words to categories in classifier code.
- Separate fit and calibration source groups, explicit positive and negative
  annotations, optional calibration-only **withhold** labels. The latter are
  not negatives. No inference from omission. Selection maximizes admitted
  calibration-group coverage without observed calibration errors (minimum
  two independent correct groups and two counterexample groups per sign).
  This is a finite-sample selectivity heuristic, not calibrated probability
  or a formal guarantee of held precision.
- Candidate sign, contrastive score, local support, provenance pins, exact
  UTF-8 byte unit intervals, source profile hash; unknown, conflict, positive
  and negative proposal remain distinct. Identical contradictory annotated
  inputs are quarantined. Prediction receipts are checked by fresh
  deterministic recomputation and invalidated by revisions/retracts.
  Individual channel models unchanged outside affected annotations.
  Group independence is declared, not independently authenticated.
- Geometry API: signed 8×8 candidate field **with validity mask**.
  Distance is axis-balanced categorical disparity over jointly admitted
  channels, with explicit intersection count; no comparison on unknown
  values. UKC's existing continuous 64D identity address is independent.
  An axis can become an emergent facet, not an authority identifier.
- Explicit delimiters form local experimental perception units, with raw
  byte identities intact. This is not a natural language parser or resolution
  of arbitrary syntactic scope. The detached adapter wraps exact existing
  input compiler results and never registers a witness, changes an anchor,
  passes an output ID, writes a weight or grants execution.
- Optional independent learned assertion-scope veto (scope.py): patterns
  admitted only from disjoint fit and cal support. A veto marks previously
  accepted cells as withheld for that *unit* without converting to negatives,
  leaves the original proposal and exact evidence available. No default
  activation, no reliable negation parser claim.

## Controlled experiment (CPU, Python 3.12.16, stdlib; no GPU/Torch)

`experiment.py` freezes 8 pairs (16 of 64 channels); training/calibration
112 authored English clauses (64 fit/48 cal) with unique declared groups.
Test clauses disjoint from fit/cal raw. Two seeds 7409, 7411 change random
draws/order and shuffled controls, **not two independent natural-language
corpora**. 48 three-clause composites per seed; 6 explicitly annotated
signed channels per composite = 576 evaluations. Other 48 schema channels
remain unknown. Positive or negative proposals count correct only when
matching the explicit held label. Sampled composites may repeat clauses;
counts are test opportunities, not independent utterances. No matched
compute/storage claim: segmentation invokes the same channel bank on three
units; the guarded arm has extra withheld calibration observations.
Unrelated-channel positives/negatives are counted as unsupported admissions,
not necessarily false world claims. The benchmark is authored lexical
controlled evidence, with shared anchor terms across splits, not a held
natural language corpus. Scores/metrics are not native language quality.

| Arm | Correct / 576 | Wrong / 576 | Abstain / 576 | All 6 labels on row correct / 96 | Unrelated admitted / 17,856 |
|---|---:|---:|---:|---:|---:|
| Whole text, no segmentation | 302 | 0 | 274 | 11 | n/a |
| Local segmented channels | 470 | 0 | 106 | 50 | 72 |
| Local + explicit calibration withhold | 446 | 0 | 130 | 43 | 32 |
| Shuffled source-label sham | 30 | 34 | 512 | 0 | 78 |

Guarded calibration uses the original training set, marks unrelated
axes as unevaluable in the authored calibration scheme and four separately
authored distractors; this is a post-baseline exploratory variant evaluated
on the same held panel, not independent confirmation. Local coverage
81.60% vs whole 52.43% and guarded 77.43%; unrelated admissions 72→32
(55.56% decrease) with coverage tradeoff. 0 observed wrong target proposals
does NOT mean 100% real-world precision. All variants remain research-only.

Falsification:

- Local: 4/1024 admitted unlabelled unrelated channels on 16 distractor checks,
  6/16 negated label-positive failures, 2/16 correct label proposals on
  lexically novel paraphrases, 14/16 abstain. Some control sentences repeat
  across both seeds. Guarded: 4/1024 unlabelled admissions, 4/16 negated
  label-positive failures, 0/16 novel paraphrases; all abstain. The system
  is still lexical, not genuine semantic understanding.
- Scope follow-up: 32 independently authored scope training/calibration
  clauses (16/16), no manually specified vocabulary inside the learner.
  On the reused eight negation cases, guarded false positives 2→0, but on a
  **fresh** held scope panel of eight nonassertive and eight asserted clauses:
  true veto 4/8, false veto 4/8. One asserted example loses two accepted
  category proposals. This mechanism FAILS a sensible deployment gate.
  It is an executable counterexample, not a promoted solution.

## Reproduction

From an exact checkout with Python >=3.11:

```sh
cd experiments/knowledge_core_unification/hmce
python test_classifier.py
python experiment.py > generated.json
python scope_probe.py > scope-generated.json
cmp results.json generated.json
cmp scope_results.json scope-generated.json
```

Measured 17/17 contract tests pass. Includes 132/132 unchanged outputs of
the **actual pinned** UKC input compiler from `../input_compiler/compiler.py`
(SHA256 2dc43c0c702dcf72232a6f1b808268be73f9bbf493ebd72444ee5942f172fdc5),
UTF-8 spans, independent multi-label admission, empty and duplicate group
refusal, explicit unknown, split leakage, local revision, retraction,
stale/forged receipt, scope controls. Initial 13-test run failed two tests
which improperly required a held example to be admitted; assertions were
changed to a calibration example for structural contracts, NOT tuning the
classifier to that held example. The held performance remains in the
benchmark. Both results files independently rerun on same CPU process
environment and byte equal. Full raw profile hashes per seed/arm are in
results.json; scope receipts and all fresh scope examples in scope_results.json.

The prototype keeps active observations and revision-head tombstones, not
full historic raw evidence (UKC/parallel atlas retains actual evidence).
It is detached, bounded in source count and raw length, not an authenticated
security boundary, not a scalable index. Each update rebuilds dependent
channels; local chart updates do not imply localized native synaptic writes.
No torch installation or GPU available in this environment, so full native
Flat training, energy budget, native readout, retention, EOS and behavioral
benefit remain untested. Do not equate this CPU lexical probe with native SNN
training or use it to bypass UKC source authorization.

## Research continuation (HMCE2 × HMCE)

1. **Typed occurrence/scope acquisition:** independent explicit byte-span
   labels for participants, negation, modal scope, nested claims, quotations
   and mixed language. Train compositional local roles on held grammar and
   domains, calibrate unknown true/false separately. Independent split by
   surface family, not just distinct strings.
2. **Heterogeneous input spaces:** common observation interface for
   token/byte events, sensory vectors, quantitative units, observed
   relations and temporal trajectories. Learned domain-local charts with
   independent masked metric, cooperative bridge only with evidence.
   Compare shared vs local charts at matched dimension, model, memory and
   evaluation budget. No category-ID or target-ID leakage.
3. **HMCE atlas coordination:** project current HMCE2 proposals into the
   parallel typed atlas only after external source qualification. Proposal
   receipt is not a witness. Preserve old immutable identity addresses,
   exact revision history and independently confirmed role/source evidence.
4. **Dendritic evidence gates:** test typed signal at pre-Mesh D1/D2 and
   scoped role binding at D3/D4, with unknown as unbound, never arbitrary
   correction of readout logits. D5/D6/D7 can test provenance, salience,
   context/retention, but no physiology ownership until causal matched
   stock/sham/opposite tests show genuine benefit on acquired owners.
5. Pre-register new full native protocol: actual tokenizer event binding,
   disjoint held scenes/role swaps, same fixed owner, matched physical ticks,
   ATP/neuromodulation and synaptic write budgets, CPU/GPU seeds, full-vocab
   free choice and EOS, old and new retention, exact rollback. Negative
   outcome keeps branch detached.

**Decision:** proceed with independent classifier research. Do not merge or
activate this candidate until held lexical-family transfer, scoped parsing,
source authorization, parity and native acquisition gates are satisfied.
