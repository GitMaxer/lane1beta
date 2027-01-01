# A76 | Local amplitude equalization preserves singleton geometry

A75's degree-adaptive allocation improved set recovery but hurt singleton
recovery under global noise. A76 separates **allocated dimensions** from
**local energy**: for each source-observed relation with k endpoints,
scale the phase sum by k^(-gamma). This is an encoding operation from
observed geometry, not a read-time target count. Expected per-coordinate
energy is then proportional to k^(1-2 gamma) under independent phases.
Positive scaling leaves the clean within-band ordering unchanged.

Ten controls include matched-width dense role FHRR, equal, sqrt/linear
degree allocation, bounded floors, and gamma 0, 0.25, 0.5. Select among
local policies by CAL equal-weighted set recall and strict singleton
accuracy averaged over clean and noise .35. Noise .7 is independent
scale stress unused in CAL. Three fresh source-entity disjoint splits,
384 HELD queries, 1,754 observed targets and 192 singletons, full 107,519
candidates unmasked. The top-k set measure still uses observed cardinality
as an evaluation diagnostic only. Local layout metadata is extra.

| Width | Selected policies | hits clean / .35 / .7 | singleton clean / .35 / .7 | unscaled equal hits | dense hits |
|---:|---|---:|---:|---:|---:|
|64|equal gamma .5 all|270 / 247 / 175|192 / 189 / 147|270 / 205 / 86|200 / 172 / 102|
|256|sqrt gamma .5 all|879 / 806 / 671|192 / 191 / 187|687 / 635 / 526|906 / 838 / 662|
|512|sqrt gamma .5/.25/.25|1268 / 1215 / 1062|192 / 191 / 186|998 / 967 / 887|1320 / 1260 / 1087|

At 256 moderate noise, energy balancing within the exact same sqrt layout
changes singleton 163→191 and set hits 784→806; at .7, 113→187 and
611→671. At 512 similarly 178→191 and 1199→1215 at .35; 145→186
and 1025→1062 at .7. Dense remains stronger in total set hits on several
widths, but worse singleton preservation. No universal default; source
degree allocation and energy shaping have separable benefits.

Each selected width has 192/192 exact same-relation delete/re-add in
a frozen layout, protecting 7,270 / 22,784 / 45,440 unrelated real
coordinates. Adaptive rebalancing would change 0/181/185 layouts
respectively and must requalify addresses, not silently rewrite them.
No source authority, unseen semantic acquisition, native integration or
equal total memory claim. A77 tests unknown-cardinality cleanup.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_energy_balanced_atlas --xml /path/to/english-wordnet-2025.xml.gz.
Source https://en-word.net/static/english-wordnet-2025.xml.gz
(CC BY 4.0 + WordNet license, pinned SHA-256).
