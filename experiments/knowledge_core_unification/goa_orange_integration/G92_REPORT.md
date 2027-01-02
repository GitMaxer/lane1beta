# G92 — real classification context/dependency is not corroboration
Official GTDB R220 ar53 metadata and taxonomy matched exactly
12,477 genome accessions. Actual NCBI taxdump acquired Jan2 2027,
explicit metadata ncbi_species_taxid, direct species→genus parent
only (no lineage traversal), 2,585 requested taxids,2,549 found,
810 direct genus links in269 genera. Exact label comparisons:

| Source views | Matched | Exact agree | Different |
|---|---:|---:|---:|
|GTDB vs NCBI R220 phylum|11775|992|10783|
|R220 family|4459|3155|1304|
|R220 genus|3805|2365|1440|
|NCBI R220 vs downloaded NCBI direct genus|1790|1685|105|
|GTDB R220 vs downloaded NCBI direct genus|1806|1241|565|

GTDB explicitly uses NCBI classification as reference (official
GTDB About/FAQ); shared lineage dependency, not independent
witnesses. Current NCBI is a different snapshot, labels not
errors or synonym-collapsed truth. Ephemeral stock HKB min2,
240 actual sampled cases (24 agreement/24 difference per row)
with distinct contexts/time vs diagnostic collapsed context:
480 separate insufficient,120 collapsed agreement insufficient,
120 collapsed disagreement conflict, 1440 actual HKB reads,
zero qualified alternatives. No production fact mutation.

Read-only dependency guard can only collapse actual source
groups via explicit dependency mapping, never split or upgrade
a nonobserved frame. Declared distinct clusters not authenticated
independence. Controlled two-group fixture observed→dependent
refuse, missing policy refuses, revocation invalidates.
Primary https://data.gtdb.ecogenomic.org/releases/release220/220.0/
https://gtdb.ecogenomic.org/about https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/
pinned files and hashes in G92_RESULTS.json; no copied raw data.
