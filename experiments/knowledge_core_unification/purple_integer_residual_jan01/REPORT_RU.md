# PURPLE Wave20 — implicit exact integer Walsh residual decoding

**Conditional positive geometry optimization, no default.** Replaces dense A and dual cache for existing shared-basis 2^-40 lattice M with compact geometry-only factor and exact integer verification, preserves identical encoded payload/source generation in every tested real source phase. Large memory savings, faster conditional cold encoding and source updates, dense/unstructured read improvements vs prior dense geometry. Strong packed-flat lattice remains cheaper overall. Tiny cache can cause pathological repeated factor construction: do not claim universal speedup.

## Algorithm and safeguards

Shared-basis Wave19 sole M unchanged. Canonical dyadic p0/p1 and exact p2=1−p0−p1, exact source ordinal; source canonical deviation ≤~1e−12 from original FP64 but exact canonical grid equality on admission; original observations untouched. Integer residual coordinates x in units Q=2^40; B = unnormalized signed Walsh columns (c0−c2,c1−c2), integer entries−2/0/2. Integer y=spectrum·sqrt(D)·Q. FWHT integer forward and adjoint on known address/mask layout, all values bounded to fit int64 including Gram/RHS. Direct Gram residual blocks via four terms of signed Walsh XOR pair spectrum, no dense D×r design or dual retained. Test compares exact integer Gram against dense matrix and old full polar Gram at256/512.

Single-slot or block-diagonal Gram: exact per-facet D[[2,1],[1,2]] inverse using integer division, reject nonintegral. Other layouts: exact integer Gram, conservative rank/condition check and Cholesky residual bound, only packed lower factor plus compact addresses/sign bits cached. Float solve proposes rounded integer coordinates, optional max2 exact defect corrections; **integer Bx=y must match every coordinate** before returning an exact canonical residual. No small floating residual, guessed source value, fallback dense factor, or approximate fact admitted. Corrupted integer signal, noninteger payload, hard work cap and factor tamper tests independently refuse. Source canonical exact verification and complete issuance still enforced, including omitted competing source and changed template proofs. No alternate authority, no shared TYPES patch.

Previous lattice payloads compatibility: LATTICE and generic ZIP that encode the identical integer spectrum safely recover; noninteger generic representation refuses. Trial modes rejected by integer decoder during candidate capture are not source admission failures. Across tested existing prior dense bytes all exact integer-compatible; no migration/repack necessary for these cases, not guaranteed for arbitrary external bytes. Independent source gate checks any valid but wrong integer signal.

Fast capture: first compute exact known numeric spectrum from input canonical residual (from observed source on acquisition, old numeric M on unchanged recode), prequalify every candidate codec by verifying same integer spectrum, then decode only best byte-cost candidate and check exact canonical field equality. No expensive inverse for losing inexact trial payloads. On failure may try next valid candidate; final issue remains inherited strict source gate. Last-anchor rebase uses existing shared prune path; no hidden source write. Work cap32MiB conservative modeled arrays, geometry maxima2MiB/512KiB/256KiB, no retained decoded content. Pair cache deducted from factor budget.

## First independent held panel

4 worlds23831 repeated48,23833 correlated48,23837 unstructured48,23839 correlated96. Each seven arms current stock flat, current stock HKB, strongest flat lattice, prior dense lattice geo, implicit integer2MiB/512KiB/256KiB. Same source+M cap, all actual source revision/ABA/revoke/reacquire/retire-anchor transactions. Every arm 1,772 exact audit+33 negatives, 3,590 scheduled+64 negatives, 25 actual transactions. Full source root/epoch/journal and ordinal/canonical field parity; source-set candidate coverage. Every one of 29 phase M generations (and encoded wire) matches prior dense lattice. Separate compatibility diagnostic on actual prior dense bytes: 235 page decodes,1,772 source-qualified fields, zero refused; 231 LATTICE mode7 +4 ZIP mode3 pages. Diagnostic timing not included in primary timings.

Initial actual geometry cache bytes, full reachable heap includes owner/ledger/cache:
| World | Dense cache B / heap B | Integer512 cache B / heap B | Integer256 cache B / heap B |
|---|---:|---:|---:|
| repeated48|2040960 /3384530|151466 /1537699|118586 /1491465|
| correlated48|1925504 /3266672|472228 /1869269|222097 /1604804|
| unstructured48|1966176 /3314909|330852 /1715818|64664 /1435231|
| correlated96|1991040 /4623151|508397 /3196607|236289 /2910023|

Read audit dense/implicit2MiB/512KiB/256KiB totals repeated400/558/404/438ms, correlated1056/853/997/1136, unstructured1765/389/776/747, correlated96 1411/952/1492/1519. This pass under shared CPU load; use fast independent panel and isolated memory below for confirmation. No universal speed claim: high cache helps dense residual factors but 256KiB can cause churn.

## Fast-capture independent held panel

4 new worlds23931 repeated48,23933 correlated48,23937 unstructured48,23939 correlated96. Current stock flat/HKB, strongest flat lattice, prior dense lattice geo, implicit plain512KiB, implicit fast512KiB, fast256KiB. Every arm1,772 exact audit+33 negatives,3,577 scheduled+77 negatives,25 actual source transactions. All phase M generations identical prior dense geo, every actual source state and proof checked; prior dense compatibility another235 pages/1,772 fields, zero refusals (227 LATTICE +8 ZIP). Same total cap; no external source or dense fallback. Note source admission still uses exact Wave19 canonical source contract.

Cold actual inverse calls in bootstrap plain→fast: repeated48 and correlated48 102→12; unstructured48 54→12; correlated96 204→24. Inexact trial payload precheck rejects 60/60/30/120 bootstrap attempts, all true candidate payloads still exact. Across complete phases fast512 verified integer solves555/552/342/788 with no integer refusal; plain621/617/369/883 plus trial refusals129/130/59/190. Direct analytic solves12/17/3/11 on fast512; no defect correction needed in held. No generated/source content in any geometry cache.

| World | Cold ms dense / plain512 / fast512 / fast256 | Full actual source update totals ms dense / plain512 / fast512 / fast256 | Audit read totals ms dense / plain512 / fast512 / fast256 |
|---|---:|---:|---:|
| repeated48 |438/544/186/202|417/430/248/338|419/412/472/396|
| correlated48 |521/482/274/230|577/520/366/442|599/568/500/688|
| unstructured48 |555/479/251/259|378/275/164/184|794/501/531/473|
| correlated96 |1138/911/442/369|750/730/659/491|1490/1443/1478/1268|

Fast512 cold wins all 4 vs dense, actual source tx totals improve 12–57%, audit reads mixed (repeated slower, correlated/unstructured faster, 96 roughly equal). Strong stock flat cold152/198/209/444ms, totals source updates161/120/77/280ms, read402/315/184/722; strongest flat lattice cold252/247/245/420, updates302/310/291/478, read411/641/189/966. Geometry fast can sometimes match/improve on flat lattice update due grouping, but flat overall storage/heap and dense reads stronger. Numeric M itself is unchanged from prior dense geo, so improvement is implementation/cost not added knowledge capacity.

## Isolated full memory and working set

Fresh independent seed24051 correlated48,24053 unstructured48, common1MiB combined cap with geometry limits as defined. Each arm exact96/96 repeated read, final47 positive+1 negative after actual revision/restore/revoke. Reachable instance graph includes source owner, encoded M and caches; RSS includes interpreter/allocator/current factor build overhead. Actual isolated:
| World / Arm | Warm heap B | Warm RSS KiB | Warm traced peak B | Geometry cache B |
|---|---:|---:|---:|---:|
| correlated / flat lattice |1335750|44604|2595533|0|
| correlated / dense geo |3276406|51352|7850038|1933696|
| correlated / integer512 |1921157|46108|3387879|523963|
| correlated / fast256 |1611215|46240|3631498|226891|
| unstructured / flat lattice |1338632|44460|2581529|0|
| unstructured / dense geo |3315964|57192|12905984|1966176|
| unstructured / integer512 |1716945|48920|5694390|330852|
| unstructured / fast256 |1436625|46156|5415040|64664|

Conditional geometry heap reduction ~41–57%, cache 73–97%, no hidden dense-factor cache. Flat remains lower. 256KiB unstructured cache retains almost only pair spectra; large factors built repeatedly rather than exceeding cap, explicated next.

## Actual cache-thrash and adversarial churn

Fresh seed24061 96 unstructured, 64 alternating context batches, 544 exact reads, 2 actual same-address revise/ABA operations. Interleaved same independent query schedule. Read total/p95/p99 ms:
| Arm | Total | p95 | p99 |
|---|---:|---:|---:|
| stock flat |438|10.73|34.53|
| flat lattice |485|12.28|15.46|
| dense geo |1411|38.65|43.80|
| integer512 |887|20.92|30.99|
| fast512 |909|20.35|36.66|
| fast256 |1338|34.50|93.90|

Dense57 factor evictions; integer512/fast512 also57 but much cheaper factor size/build; fast256108 factor builds (most cannot fit, not counted as evictions), worse tail than dense. Source revision totals dense221ms vs integer512130/fast512133/fast256211, stock flat61/flat lattice314ms. Current bounded model favors **512KiB conditional geometry decoder**, not smallest cap. No global repack, no cap expansion. Final exact source/geometry state checked.

Separate adversarial prior Wave19 fixture using IntegerGate/FastIntegerGate at256KiB: last exact anchor retirement recodes4 dependent pages, 32 fields reverified, only1 current source fetch. Each 64 genuine local ABA revisions, all 32+1− read audit; max error8.12e−13 both, no drift. Source-only one witness changes epoch with same M/root, old issuance object stale, no false recovered fact. Invalid source revision rollback and explicit pending immutable-cap refusal. Read old issuance returns stale. Malformed/omitted slot refusals independent.

## Decision and limits

A real conditional improvement in HKB geometry implementation: exact same bits/digest and less retained factor state, fast codec precheck substantially reduces cold/refresh costs. Packed flat remains strongest overall in these worlds. No runtime/default activation and no claim native Ziwago free response/EOS, GPU, biological equivalence or generalized knowledge capacity. For further research: exact factor locality selection/cache admission based on expected reuse and structural rank under fixed cap; preserve strong flat control and explicit tail-latency refusal. Consider sparse direct integer dual analytic blocks only with exact Bx=y and canonical source check.

Final focused accumulated regression **167/167 passed** in57.940s (10 new exact integer/fast source controls). Repro `python -m experiments.knowledge_core_unification.purple_integer_residual_jan01.benchmark 0` (0–3), `...fast_benchmark 0` (0–3), `...adversarial plain` (plain/fast), `...heap_panel integer_fast_256k correlated` (four modes, two regimes), `...stress`. OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1. Inspectable raw JSON and summary. No remote writes.
