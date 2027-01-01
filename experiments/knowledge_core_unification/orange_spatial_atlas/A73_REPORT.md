# A73 | Typed local rotation vs commuting operators on actual graph

This tests whether noncommutative local rotation helps preserve order
in a source graph, separate from category accuracy. It is inspired by
[RotatE](https://arxiv.org/abs/1902.10197) and
[QuatE](https://arxiv.org/abs/1904.10281), not a reproduction.

Official OEWN 2025, 107,519 synsets, 22 directed relation labels. Remove
all relation labels in both directions for each unordered CAL/TEST
entity pair, so an inverse link cannot leak a tested direct pair.
The same 64 FP32 point parameters and 32 FP32 parameters per relation
are optimized in three arms, using common starting values and sampled
FIT negatives, matched epochs, and CAL selection. Full FIT-seen entity
pool (86,402–86,459 per seed), no filtering other known true targets.
The point and relation parameter payloads match; runtime/optimizer
overhead is not a matched deployment measurement.

* Flat: additive 32 parameters expanded into 64 coordinates.
* Phase: 32 independent commuting complex rotations.
* Rotor: 16 local quaternion rotations, each parameterized by ordered
  rotations in two fixed planes, two parameters per block. No full
  Clifford algebra or uncontrolled increase in relation parameters.

## Direct held pair recovery (3,152 queries)

| Seed | flat MRR / strict top1 | phase MRR / strict top1 | rotor MRR / strict top1 |
|---|---:|---:|---:|
|12601|.08737 / 57|.02469 / 5|.02229 / 3|
|12602|.08643 / 53|.02113 / 1|.02256 / 4|
|12603|.09535 / 59|.03000 / 7|.03048 / 5|

Flat was substantially stronger. Rotors did not give superior direct
recovery. Absolute accuracy remains low in every arm.

## Actual ordered two-hop graph paths

For each seed sample 1,024 pairs of distinct relation orders from
observed paths, with unique distinct endpoints in the active graph.
Correctness is contrast of the two order-specific projected points to
both observed endpoints. This is a paired diagnostic, not full-pool
source discovery. Non-FIT paths contain at least one edge from CAL or
TEST (not pure TEST); neither is a FIT-positive edge. The commuting
arms use analytic common composition to remove roundoff masquerading
as order; all 3,072 contrasts tie exactly. Rotors are composed in FP64.

| Seed | rotor FIT-only correct / n | rotor non-FIT correct / n |
|---|---:|---:|
|12601|248/439|314/585|
|12602|213/378|419/646|
|12603|242/410|359/614|

Combined 703/1227 FIT-only (57.3%), 1092/1845 non-FIT (59.2%).
All rotor contrasts are decisive, average order displacement about
0.094–0.116, but the paired advantage is modest. Full-pool endpoint
ranking is still much worse for rotors (non-FIT MRR .0993/.1358/.1179)
than flat (.3034/.3317/.3295). A local algebra can encode order, but
does not by itself learn the semantic relation laws. Keep topology,
metric, and source qualification separate; no native integration or
default promotion.

Reproduce: `python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_typed_rotation_atlas --xml /path/to/english-wordnet-2025.xml.gz`.
All results in A73_RESULTS.json. Source
https://en-word.net/static/english-wordnet-2025.xml.gz (CC BY 4.0 +
WordNet license, pinned SHA-256).
