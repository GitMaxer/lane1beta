# GOA-YELLOW: exact source-diverse compatibility witness

## Structural theorem and scope
For the current explicit HKB positive-observation compatibility contract, different source labels can be compatible only when (subject,predicate,object) is identical. If a compatible clique has two different sources, those two share proposition p; every other vertex differs in source from at least one of the two, hence also has p. For a single-source clique the objective is only that source's weight and one observation suffices. For each proposition p, all observations of p are mutually compatible (functional different-object clashes do not apply). Therefore

max over compatible cliques C of sum_{s in unique_sources(C)} w(s) = max over observed p of sum_{s observed for p} w(s).

Weights are explicitly caller-chosen bounded nonnegative integers (all and only current source labels, <=1e6 each). Choose one actual record per positive utility source, least ID; tie by lexical proposition; sorted witness. Zero all sources gives empty objective0. Labels are actual HKB source independence-group labels, not evidence that sources are statistically independent, reliable or true. Same source paths and duplicate observations do not inflate utility. A source-diverse compatibility witness is not causal support, confidence, a fact, or generic maximum-cardinality clique. No HKB write or graph/geometry authority.

Declared compatibility contract: hkb-positive-cross-source-identical-proposition-v1. Exact upper guarantee is relative to that specific policy. If later classifier allows cross-source nonidentical propositions, this theorem MUST NOT be applied as a maximum of that new graph; integration should pin/check the actual graph contract. Public result and audit carry contract ID; a mismatching requested ID refuses. No global memory.

## Implementation
Public source_diverse_witness(world,view,verification_budget,utilities,owner,total_budget,mode='theorem') independently verifies current complete typed GraphView, caps all work, builds exact current source group dictionary without graph construction, validates full current owner/generation/scope, and independently rereads every candidate from actual HKB records (typed/schema/source pin checks) for sorted proposition/source/id aggregation. Audit computes exact upper from all candidate groups, validates each selected witness row positive and one/source, common proposition, exact objective and canonical optimum. Sorted direct reference uses ordered grouping production and independent hash audit, equally exact. No externally supplied prior graph or verifier. Standalone audit_source_witness repeats full current verification and audit for arbitrary claimed witness and score, independently upper-certifies all current groups; caller checks audit.ok and score==exact_upper. On cutoff/refusal no executable witness. Graph B&B generic controls group-aware exact branch/exclude; duplicate-source exclusion safe (remove redundant vertices without utility change); distinct-group sum bound and weighted proper coloring bound on graph with same-group adjacencies excluded. Sum of max weight per proper color upper is standard weighted clique bound (Scientific Reports 2024 DOI 10.1038/s41598-024-59689-x, original code only). No semantic promotion. Generic complete solver claim separately checked against audit optimum. Local source objective is independently audited even if generic search truncates. Output escrow retains affordable best witness.

## Frozen full-current-view panel
Protocol 6a76ba2f39c36d9c27ea09f78658628043ed767f2922218436909b56077a23be. Fresh 84 actual Maps: 3 seeds x4 sizes 8/24/64/128 x7 sparse/dense/forbidden-heavy/typed-chain/mixed/duplicate-source/multisource-proposition families. Full cap plus n*100 and n*400 each identical total budget including verification, group preparation, producing, audit and generic graph construction. Full optimum objective sum1242 per panel.

| Full cap | verified/84 | independent optima | utility sum | all work | graph-sunk work only* |
|---|---:|---:|---:|---:|---:|
| theorem hash production/sorted audit |84|84|1242|324075|324075|
| sorted direct/hash audit |84|84|1242|324075|324075|
| greedy |84|74|1141|2332325|464947|
| group-cap exact B&B |84|84|1242|4018335|2150957|
| weighted-color exact B&B |84|84|1242|2960546|1093168|

*Subtract only verified graph construction cost from generic baseline (current verification and all-group audit retained). Hash production 48,719 vs sorted78,104 but independent audits reverse costs, **total equal**; recognition of exact structure is useful, not beating straightforward strong direct grouping. Against strongest exact B&B, theorem reduces full logical work89.05%, or70.35% with graph cost already sunk. Stronger quality than greedy, but no claim about semantic accuracy, actual source reliability, CPU/ATP, or native spikes. Under cap n*100 theorem and sorted84/84 optimum, generic all0/84; n*400 theorem and sorted84/84, generic all35/84 verified/34 optimal, score347 vs1242. Conservative audit reserve and graph construction contribute to generic cutoffs: controlled separately below.

## Fresh graph-sunk control (stronger, no graph building during measured operator)
Protocol f7b5b94310c1b9c3f401e1562e7a4f38fd054feceab897306e5c140ff40b0bbf. 56 fresh actual Maps, two new seeds, same sizes/families. Graph built inside trusted benchmark using same verified immutable actual view, treat construction common sunk cost only. Each operator independently re-verifies current view, group and all-candidate audit. Generic controls use proven tighter reserve 40+n*(37+L_n)+s*(17+L_s), based on audit accounting, no empirical tuning. Graph-sunk is benchmark-only; no public external cache acceptance.

| cap | method | verified/56 | independent optima | utility sum (truth880) | full charged incremental work |
|---|---|---:|---:|---:|---:|
| n*100 | theorem / sorted |56|56|880|216197 each|
| n*100 | greedy |48|29|423|261565|
| n*100 | group cap |48|29|423|272326|
| n*100 | weighted color |48|29|423|272323|
| n*400 | theorem / sorted |56|56|880|216197 each|
| n*400 | greedy |56|45|771|310334|
| n*400 | group cap |56|56|880|824254|
| n*400 | weighted color |56|56|880|562432|

Both theorem and sorted exact achieve same verified output under all tested caps; at n*400 graph-sunk strongest exact weighted-color costs 2.60x. Negative: hash grouping does not beat direct sorted grouping total with dual audit, weighted color sometimes slower than group cap on multi-source proposition families, and generic controls may be appropriate for a different weighted objective/policy. Source-only optimum doesn't solve proposition-diversity or generic clique; in current classifier any clique maximizing multiple distinct propositions must be single-source, suggesting separate per-source decomposition for future proposition objective.

## Validation
511 nonempty actual authored HKB subsets, each with varying zero/positive source utilities, brute-force oracle across all compatible subsets for all five methods; 40 fresh actual n<=10 randomized brute cases. Generic weighted-group B&B both bounds against independent subset oracle across all simple graphs n<=5 and two group patterns. Explicit repeated-same-source, identical-proposition multi-source, distinct-prop functional clashes, zero/ties, tampered utility coverage (missing/foreign/duplicate/negative/bool/too large), forged source/current generation/owner/omitted record/incomplete view, impossible score/cross-proposition/duplicate source/zero utility/foreign ID all refuse. All grouped budget values from zero to exact successful cap on authored case; exact and one-less on every full fixture. Every verified large benchmark witness explicitly checked against actual pair classifications and exact audited upper. Recommend opt-in source objective-specific operator when explicit user utility is supplied and contract known, not a surrogate evidence score or generic clique replacement. No native qualification.
