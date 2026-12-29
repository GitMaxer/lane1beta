# Wave A1: sparse hierarchical factor geometry — measured first pass

## Distinction and literature

Exact public RFC branch comparison at research/zano-relational-fiber-connectome +7 from main d8bce5d: RFC06.md blob211d61ea, RFC07.md3c9f2a94, hierarchical_geometry.py ed6563e4, adaptive_hierarchy.py8dc831c4. Their hierarchy is a certified geometric neighbor index/region planning and adaptive portal/region repair, not inductive multi-label membership or sparse semantic factor dictionary. This detached prototype does not reimplement those planners.

Primary motivations: Lee & Seung, [Learning the parts of objects by non-negative matrix factorization](https://www.nature.com/articles/44565), 1999; Mairal et al., [Online Learning for Matrix Factorization and Sparse Coding](https://jmlr.csail.mit.edu/papers/v11/mairal10a.html), 2010. Here a small fixed multiplicative NMF plus deterministic sparse projected code is only an exploratory engineering mechanism, not a claimed implementation of their convergence results or a model of actual biology.

## Fixed experiment

All three fixed seeds71/97/131 × additive and entangled sensory worlds. Four facets × six values =1296 combinations, random sparse hidden sensory atoms, disjoint old/new/heldout combinations. Old phase has four values/facet; additions expose new values in <=2-factor novel combinations, withheld high-order test has 3/4 novel values simultaneously. Two train observations per combination, one val/test; all example labels supplied for supervised membership training only. Each row has four leaves, overlapping parent labels and grandparent labels. Inference API sees sensor vector only; graph edges learned from observed train label containment, not generated graph. Same train/validation rows, common fixed validation threshold grid. Controls: dense ridge direct features, random same-size dictionary/same coding law, flat nearest label retrieval, 7-neighbor voting, exact sensory lookup. Retrospective full training rows used for all after-stage head fits: this is stable coordinate growth, not online replay-free learning. Random dictionary is deliberately no fitting, fair dimension/solver control; dense ridge has direct access to every sensory coordinate.

4/4 deterministic tests pass; all six runs actual CPU one thread, elapsed1.177s, peak RSS41680KiB. Raw per-model metric/timing summaries in raw_waveA1.json.

## Average results over three seeds

Leaf micro-F1 / full-label raw exact on withheld high-order compositions after addition:

| Sensor | Sparse learned | Dense ridge | Random sparse | 7-neighbor | Flat NN | Exact lookup |
|---|---:|---:|---:|---:|---:|---:|
| Additive | .993/.453 | **1.000/.783** | .576/.000 | .895/.163 | .723/.000 | .000/.000 |
| Entangled | .842/.043 | **.983/.267** | .420/.000 | .882/.157 | .722/.000 | .000/.000 |

Old heldout leaf micro-F1 before→after: additive sparse .996→.998, dense1→1; entangled sparse .912→.898, dense1→1. New test additive learned sparse1.000 vs dense1.000, entangled .885 vs .999. Parent/grandparent/closed hierarchy metrics in raw report; all models get same learned closure, not a candidate-only advantage. This is genuinely greater compositional performance than random and simple nearest retrieval in favorable geometry, but **not better than dense ridge**, and worse than graph voting on entangled high-order. Exact lookup fails all noisy unseen inputs as expected; not a serious competing interpolator.

Stable axis IDs, old dictionary bytes and coordinate prefix exact all6/6 after append. New suffix still activates on 0–11.8% of old heldouts (train-only cutoff estimated at 98th percentile old val residual); old label predictions are not guaranteed. Mean 6 nonzero old codes and ~11.7–11.9 after growth; dense numeric solver means no sparse hardware speed claim. Inverse correction of one observed label at fixed actual coordinate via cross sufficient-stat difference vs full replay coefficient max2.8311e-15, predictions max2.4598e-15, gram exact6/6. This is arithmetic equality within numerical tolerance, not bit-exact unlearning, no axis/semantic forgetting, no live model.

Model payload lower bound (numeric arrays only) sparse old22,080 bytes vs dense31,040; after-growth sparse35,136 > dense31,040; nearest/graph rows1,118,464. Model metadata and overhead excluded. Direct batch dense product far faster here (~0.009–0.015ms per batch vs .65–1.3ms sparse on additive); no speed/memory promotion. Sparse encoding uses dense iterative arithmetic; a sparse code does not imply sparse physical work.

## Hierarchy semantics and failure modes

Learned containment edges:171–183 depending seed, ~141–147 overlap explicit generator ancestry, 31–37 additional edges relative to explicit DAG. Additional edges are *not all false*: overlapping membership implies legitimate logical containment beyond generating edge list. Independent exhaustive post-fit audit over all1296 combinations per seed found actual logical false containment edges 0/1/1 across71/97/131 (same both sensory modes), including leaf18→grand38 and leaf10→grand39. The learned relation is conditional empirical containment, not proof of causal category parenthood. Audit only evaluates, not tunes. Grandparent labels often saturate across multi-facet rows; don't infer general semantic hierarchy recovery from closed micro-F1 alone.

## Decision and next gate

Positive proof-of-concept for learned factorized geometry and stable append-only coordinate identity. Strong dense negative, entanglement negative, no production claim. Next independent wave should address representation cost and capacity: learn residual dictionary from actual novel support with validation-only axis budget, compare replay-free local sparse membership (freeze prior coordinates, add bounded cross stats) vs explicit full replay; independently test learned containment under intervened cooccurrence shifts and preserve uncertainty when support insufficient. Add scaling curve over facets, observation width and membership cardinality; measured retrieval cost and parameter/temporary bytes. Never use hidden factor IDs or true parent table in inference/calibration. No native/source/public changes.
