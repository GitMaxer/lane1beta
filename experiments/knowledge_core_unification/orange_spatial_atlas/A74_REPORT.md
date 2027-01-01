# A74 | Typed source-local neighborhoods, independent of metric

Instead of asking an unlabeled metric to invent missing graph edges
(A70/A72), encode observed OEWN 2025 outgoing relational neighborhoods.
Entity and relation phase identities are random canonical addresses,
not learned meanings. Each local C has the same 64/256/512 real-coordinate
budget: dense role-bound FHRR sum, disjoint equal relation bands, or
half shared/half disjoint. The random codebook is shared across arms;
local layouts carry additional relation/offset metadata, so this is a
matched numerical payload, not equal total system memory.

Three independent seeds, stratified by observed degree (up to 4, 8, 16,
above 16) and single/multiple target, 864 query instances, 4,470 observed
target instances. Full 107,519 synsets compete without masking. Set
recall@k uses the true cardinality solely as an evaluation diagnostic;
it is not a self-estimated stop count or an open-world truth decision.

| real dimensions | dense set hits | local set hits | hybrid set hits | dense/local/hybrid singleton exact (of 432) |
|---:|---:|---:|---:|---:|
| 64 | 480 | 606 | 351 | 117 / 432 / 119 |
| 256 | 2177 | 1543 | 1754 | 302 / 432 / 289 |
| 512 | 3155 | 2313 | 2747 | 378 / 432 / 366 |

The local atlas retains singleton identity even at 64 dimensions and
isolates actual observed relation deletion. For each width and local
policy, 432/432 same-relation delete/re-add reconstructions are exact.
Other relation bands preserve 16,242 / 64,816 / 129,570 real coordinates
in equal-local, 8,130 / 32,412 / 64,816 in hybrid. This excludes the
hybrid shared region, which intentionally changes. No topology change
or source lifecycle gate is inferred from this numerical proof.

Dense superposition performs better at higher width for multi-valued
relations, so disjoint equal allocation alone is not a general winner.
A75 tests degree-adaptive allocation versus balanced bands on distinct
CAL/HELD source entities under matched noise. No claim of unseen
semantic link discovery or organism integration.

Reproduce: `python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_typed_neighborhood_atlas --xml /path/to/english-wordnet-2025.xml.gz`.
Source https://en-word.net/static/english-wordnet-2025.xml.gz,
pin recorded in A74_RESULTS.json (CC BY 4.0 + WordNet license).
