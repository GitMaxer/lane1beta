# A72 | Learned matched Euclidean vs hyperbolic concept geometry

A70's arbitrary landmark/radial maps were insufficient. This experiment
learns the point coordinates themselves from the official OEWN 2025
noun hierarchy (same pinned archive, 71,864 nouns, 74,224 direct edges).
It is inspired by [Poincaré embeddings](https://arxiv.org/abs/1705.08039),
not a reproduction of their published task or training implementation.

## Protocol

* Three independent splits (12501–12503), one positive direct hypernym
  held out per multi-parent child; 2,312 absent edges in each FIT graph,
  including separate 128 CAL and 256 HELD children. The known alternate
  parent remains; all nouns except self compete. No filtering other true
  targets. The graph source is external observed knowledge.
* Equal 64 real FP32 point dimensions (256 B/entity), common initial
  random point coordinates, same ordered batches and 8 negative samples
  per FIT positive, 12 epochs, two step sizes. The negative sampler
  excludes observed FIT parents/self, not omitted true edges. This can
  introduce false negatives. The two metrics use Euclidean distance and
  Poincaré ball geodesic distance; the latter uses retracted RSGD with
  the conformal metric factor and a bounded radius. Origin-step scaling
  and per-node clipping are explicit. Both use a negative-distance
  sampled softmax, not target-aware readout.
* CAL selects checkpoint and learning rate plus optional FIT depth
  penalty. HELD never selects a model. A shortest-path/common-neighbor
  FIT graph diagnostic is not a matched-memory representation.

## HELD (256 queries per independent seed)

| seed | Euclidean MRR/top-10 | Poincaré MRR/top-10 | FIT graph diagnostic MRR/top-10 |
|---|---:|---:|---:|
| 12501 | .003321 / 2 | .003962 / 3 | .009151 / 15 |
| 12502 | .009180 / 5 | .004178 / 3 | .009060 / 17 |
| 12503 | .003807 / 3 | .006167 / 4 | .006890 / 14 |

All arms have **0/768 strict full-pool top-1**. Selecting hyperbolic
geometry is not justified: mean MRR is .00477 versus .00544 Euclidean
and .00837 for FIT source topology. The Poincaré model improves two
panels but loses one substantially. Neither performed reliable direct
link recovery. The graph diagnostic also fails top-1.

No new facts, exact knowledge authority, native transfer, or production
default is claimed. Next, separate typed operators and ordered path
structure from an untyped metric. Cold-start entities, alternate
positives, directed graph evidence, and harder negative sampling merit
separate experiments. Keep the explicit source topology independent of
its geometry.

Reproduce: `python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_learned_hierarchy --xml /path/to/english-wordnet-2025.xml.gz`.
Full numerical results are in A72_RESULTS.json. Source:
https://en-word.net/static/english-wordnet-2025.xml.gz (pinned SHA-256
in the script; CC BY 4.0 and WordNet license).
