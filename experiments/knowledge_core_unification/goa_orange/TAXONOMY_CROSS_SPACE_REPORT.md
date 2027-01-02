# CSA35 — actual bounded lineage cross-space atlas

Research category-prediction component only. No HKB write, native runtime, graph traversal, biological sequence/function analysis or verified taxonomic identity assertion.

## Dataset and provenance

Official GTDB R220 ar53 metadata from [GTDB release 220.0](https://data.gtdb.ecogenomic.org/releases/release220/220.0/) file ar53_metadata_r220.tsv.gz, SHA256 cf2bb46db5e731034c527e243c194720834f593daac87a177bf3033565a91c6c. Read only accession, provided GenBank assembly alias, GTDB genome representative, named NCBI species taxid, and supplied GTDB/NCBI seven-rank classification strings. Actual exact same accession row supplies both views, which are dependent classification sources (GTDB metadata contains NCBI taxonomy); no independent observations or validation of biological truth. No other fields used (no sequence, function, phenotype, location or clinical metadata).

12,477 distinct accession rows → 6,971 unique complete lineage-pair assertions (5,506 exact duplicate pairs removed). Before dedup, merge related assembly aliases, GTDB representative/species, identical paired assertions, explicitly named NCBI species lineage and valid species taxid into leakage-prevention components. 5,774 distinct species components, largest contains 17 deduplicated pair assertions. Related accessions with differing lineage strings are preserved as conflicting observations in one component, never independent truth votes. 47 deduplicated rows have domain disagreement. Empty rank strings remain missing; target absence is not a negative taxon or a prediction target. NCBI named order/family/genus present in 3,159/2,363/1,975 of 6,971 deduplicated pair assertions respectively.

72 locked split panels: both translation directions, order/family/genus (only observed source prefix through requested rank, no deeper source species string used), six fixed seeds, species-component held and entire source immediate-parent category held. Context groups union every shared parent literal with all related species components, hence no species component or source parent category in more than one FIT/CAL/HELD split. Context groups GTDB source 66/167/564, NCBI source 28/57/86 (order/family/genus). Source context experiment necessarily excludes absent parent ranks: 3,268/3,812/4,608 NCBI-source pair rows respectively, no GTDB-source exclusions. FIT/CAL/HELD assigned 60/20/20% component counts (not row counts). Source/target shards hash-pinned; CAL/HELD target files physically separate, predictions committed from FIT targets and observed source strings before opening target audit. Group creation uses provided source/target species metadata solely to avoid split leakage, not as model input or target label dictionary outside FIT. No claim independent duplicate seeds.

## Models / strong controls

* Raw exact name and unique FIT-vocabulary normalized name (casefold / Candidatus / GTDB-style suffix string heuristic, not verified alias); raw exact name may output an unseen target string as a **hypothesis**.
* FIT-only majority, direct conditional frequency lookup with exact source prefix/name+parent/name, normalized-name key and direct ancestor-prefix/name backoff, 1 or 3 group minimum. These are explicit string observations and dictionaries, no graph navigation or inferred parent paths.
* Independent FIT-selected open-vocabulary lexical transfer: six raw/suffix/Candidatus string rules selected on observable source form (four possible patterns), weighted FIT species-group match, bounded 40B logical rule storage. This stronger open-name transfer baseline was added to challenge learned closed-vocabulary geometry, no HELD rule selection or target dictionary. Unseen output remains a prediction only.
* 64D rank-factorized direct string geometry: four 16D factors (target rank name lexical n-grams, rank-name deterministic unit sign vector, immediate parent lexical n-grams, higher supplied prefix lexical n-grams). Missing name maps to zero factor. Only FIT target paths form the geometric codebook. Full affine ridge and weighted centered orthogonal Procrustes (both 33,280B); factorized block-diagonal ridge (8,704B); context-conditioned local diagonal slope/bias residuals on the factorized base within **33,280B total parameter + explicit context-key** cap. Choose contexts with ≥5 FIT independent species groups, rank by count, shrink ng/(ng+8); unknown context falls back to factorized base. Exact regularized reduced-rank ridge via Cholesky-whitened cross-covariance SVD at actual local model's parameter budget (not merely same upper cap). All ridge variants choose lambda from same four candidates, three FIT species-group folds, vector code MSE. All have identical target codebook and source feature dimensions; predict nearest FIT target-path code by cosine, confidence top distinct-label margin.
* FIT weights one total per species component. Independent one-shot CAL selects widest confidence threshold achieving empirical ≥90% accuracy and ≥5 served groups; CAL evaluation uses species components for species panels and connected **parent context components** for entire-context panels, not species counts as fake context sample size. HELD scoring uses same grouping; species-weighted metrics also stored. Not a conformal or statistical guarantee. Missing target labels excluded from accuracy, separately count served unsupported candidates. Closed FIT target vocabulary accuracy ceiling explicitly measured; seen/unseen target and missing source rank subsets reported with conditional group weighting.

## Real results

72 split panels ×11 methods = **792 arm summaries**, 84,314 held source-pair instances across panels, 927,454 arm-level held instances, 598,587 with actual named target (repeated across seeds/methods, not unique records). All 72 original geometry prediction commitments identical after adding final seen/unseen subset audit. No HELD optimization, no semantic claim.

Mean panel group-weighted raw top-1 target-label accuracy, species-held:

| Direction | rank | direct frequency1 | full affine | local factorized | budget-matched reduced ridge | normalized name |
|---|---|---:|---:|---:|---:|---:|---:|
| GTDB→NCBI | order | .789 | .787 | .775 | .784 | .705 |
| GTDB→NCBI | family | .913 | .909 | .896 | .907 | .819 |
| GTDB→NCBI | genus | .863 | .824 | .784 | .812 | .856 |
| NCBI→GTDB | order | .664 | .701 | .524 | .697 | .306 |
| NCBI→GTDB | family | .482 | .477 | .352 | .475 | .269 |
| NCBI→GTDB | genus | .284 | .252 | .227 | .248 | .209 |

Local residual improves its own block-factorized base 35/36 species panels (+.021 mean), but **loses 36/36 to full ridge** (−.065), wins only 1/36 against actual-budget matched reduced-rank ridge (−.061), and 1/36 against direct frequency (−.073). No support for general local geometry superiority. NCBI→GTDB order with partial source strings does benefit from full affine geometry over frequency (.701 vs .664), not from local restriction. Qualified species predictions: direct GTDB→NCBI order/family/genus coverage .610/1.000/.890, accuracy .924/.913/.898; full affine coverage .670/.997/.909, accuracy .917/.911/.893. These empirical CAL gates can miss target 90% on HELD; target facts remain unverified.

Whole unseen source parent-context, group-weighted mean raw accuracy (context components, not species counts):

| Direction | rank | target label in FIT ceiling | direct frequency1 | full affine | local | matched reduced | normalized name | FIT open lexical |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GTDB→NCBI | order | .324 | .020 | .148 | .128 | .177 | .401 | .366 |
| GTDB→NCBI | family | .074 | .023 | .026 | .019 | .026 | .337 | .335 |
| GTDB→NCBI | genus | .316 | .137 | .072 | .082 | .071 | .470 | .429 |
| NCBI→GTDB | order | .338 | .048 | .048 | .003 | .024 | .150 | .420 |
| NCBI→GTDB | family | .122 | .028 | .013 | .030 | .027 | .246 | .697 |
| NCBI→GTDB | genus | .023 | .000 | .007 | .009 | .007 | .325 | .762 |

Structural limitation: closed FIT vocabulary cannot emit unseen target names. All geometric/dictionary arms score zero on unseen target categories. On NCBI→GTDB omitted contexts, open lexical predicts unseen target categories .633/.725/.765 (order/family/genus conditional context-weighted subsets), not identity discovery; string conventions dominate. Context local residual cannot transfer to unseen parent keys by construction; any difference vs factorized base comes from FIT-selected lambda, not new-context orientation learning. Local/factorized equal 34/36 unseen-parent panels.

All closed geometry refuses all unseen contexts under context-component CAL gate except orthogonal on one GTDB→NCBI genus panel (~.012 average coverage); raw normalized-name genus qualifies 2/6 (~.051 average coverage), open lexical GTDB→NCBI genus qualifies 1/6 (.0048 avg coverage) but HELD accuracy .559. Open lexical NCBI→GTDB family/genus qualify only 2/6 and3/6, coverage .290/.382 averaged over all six panels; mean accuracy among nonempty served HELD panels .786/.864, both below desired .90. Thus no default target-name acquisition or authority. Many missing NCBI metadata labels remain unsupported: e.g. direct frequency family serves 5,447 absent target entries across six species panels in addition to its high named-target score; these cannot be counted correct or as verified knowledge.

## Cost and decision

Global/orthogonal 33,280B, local 16,299–33,277B (7–22 context residuals), actual-budget reduced ridge 15,872–32,256B, factorized 8,704B, **all plus shared FIT target codebook** 20,169–851,171B. Compact direct frequency inference dictionary 18,138–292,407B with retained group counts, no full FIT rows needed after fitting; open lexical40B numeric rule payload (Python overhead excluded). Median global FIT11.2ms + FIT CV135.9ms, local21.0ms+238.8ms CV, matched reduced12.8ms+150.8ms CV; batch CAL+HELD candidate inference global41.0ms/local44.1ms/direct23.6ms (CPU component measurements, deterministic feature cache shared; no RSS, HKB read or native latency claim). Exact-name and rule-based methods avoid geometric codebook.

Preserve simple explicit conditional/name controls and unknown/ambiguous refusal; full numerical affine geometry is an optional rank-context predictor under known FIT vocabulary, not a way to acquire new verified taxonomy. The strong same-budget local hierarchy hypothesis failed; do not promote. This is a useful domain-transfer boundary demonstrating actual structured source naming vs physical sensor geometry.

## Reproduction

    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_taxonomy_cross_space --archive /path/ar53_metadata_r220.tsv.gz --shards /path/csa35 > csa35.json
    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_taxonomy_lexical_transfer --shards /path/csa35 > csa35lex.json

Full compressed result/split manifests and prediction commitments included; no raw metadata files committed. 198/198 complete atlas tests passed locally.
