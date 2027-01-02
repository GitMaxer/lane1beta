# G38 – compact exact separate factor product receipts

A product rank may duplicate thousands of source pins, role records,
coordinates and chart versions. Canonical encoding interns individual
lineage atoms, per-factor common lineage, remaining lineage sets and
vectors, and repeated contribution records. Retain each local factor's
scale, share, score, coordinates, partial unknown rank where relevant,
map digest, refusal, and actual/shared HKB read counters. Validate
canonical tables, bounded inventories, nonfinite values, exact score
reconstruction and aggregate call accounting. SHA256 detects corruption,
not source authenticity. Decoded object never restores a live HKB lease or
native grant, even if exact bytes.

12 controlled actual HKB panels. Full product1,728/1,728 and partial432/432
exact restored ranked candidates, all factor data and source lineage.
| Product | Naive JSON | Compact | Strong gzip-naive | Compact+gzip |
|---|---:|---:|---:|---:|
| Full | 48,229,343 B | 740,411 B | 1,389,796 B | 289,799 B |
| Partial | 21,069,660 B | 450,806 B | 9,377,270 B | 191,721 B |

Compact+gzip is4.80×/48.91× smaller than byte-exact gzip-naive in
these fixtures. Partial naive per-row source sets exceed gzip's local
window, so interning helps disproportionately; not universal compression.
Median compact pack44.27/20.30ms, typed restore91.34/31.42ms full/partial.
No network, energy, RSS or live-authority claim. Do not pack purely to
score; useful for explicit diagnostic transport/archive, with required
source-current requalification when consumed.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_compact_product_atlas
