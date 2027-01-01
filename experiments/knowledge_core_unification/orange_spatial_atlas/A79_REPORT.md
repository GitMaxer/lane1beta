# A79 | Exact nested typed C64 → C256 → C512

Build each dimensional extension from disjoint relation slices, not by
reassigning previous coordinates. Complex-width bands are 32, 96, 128
(64 +192 +256 real coordinates); stateless phase address is absolute,
each relation is a union of disjoint local spans. The read uses their
joint dot product, not an external target mask. The source-observed local
sum is energy-normalized by inverse square root degree. Layout metadata
is additional, as in A74–A76.

Three fresh OEWN source-entity disjoint splits, 384 HELD queries,
1,799 observed target instances, 192 singletons, full 107,519 candidates.
Set recall@k uses observed k only for evaluation. CAL compares clean and
.35 relative noise; .7 noise unseen in calibration. Select one fixed
nested policy averaged across all widths, rather than independently
switching policies (which would invalidate the prefix). All three CAL
panels select equal allocation in base 64 and sqrt-degree extensions.

| Width | contiguous sqrt hits 0/.35/.7 | coherent nested hits 0/.35/.7 | coherent exact singleton 0/.35/.7 |
|---:|---:|---:|---:|
|64|325/256/116|273/243/161|192/185/143|
|256|920/840/684|850/791/642|192/192/191|
|512|1338/1271/1089|1291/1221/1044|192/192/192|

Coherent nested has a modest set-recall cost at 256/512 but robust
singleton and exact prefix on every participant. The fixed nested-sqrt
alternative at 512 gives 1335/1249/1077 (near contiguous sqrt), but loses
base-64 noisy singletons (150/65 versus 185/143). This illustrates why
one fixed policy is needed across widths, not separate width winners.

Both true width transitions preserve all 384/384 numeric chart prefixes
and all 384/384 address prefixes (768/768 each total) in every fixed
nested policy. Contiguous policies preserve none. Coherent selected
source-local same-relation deletion/addition in frozen layout restores
192/192 at every width, protecting 7,254 / 23,586 / 45,320 unrelated real
coordinates. This is a geometric lifecycle component, not a source
qualification guard or native integration. New relation insertion or
layout policy change is a distinct requalification, not prefix-preserving
by assumption.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_nested_typed_atlas --xml /path/to/english-wordnet-2025.xml.gz.
Source https://en-word.net/static/english-wordnet-2025.xml.gz
(CC BY 4.0 + WordNet license, pinned SHA-256).
