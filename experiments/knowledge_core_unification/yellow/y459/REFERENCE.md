# Y459 — Global simultaneous multi-row full-vocabulary protected FIT margin solver

**Status:** detached prospective FIT-only mathematical solver and actual FIT receipt verification. No held label, no live matrix write, no new model route, no force of EOS. Native evaluator receives only sparse selected candidate columns after exact local snapshot check; independent physical generation and held tests are required. No independent CAL qualification claimed.

## Exact real problem and finite workset

For frozen actual final `decoder_input` rows, protected old matrix A, new eventful FIT rows X, projector W and full ordered vocabulary V, old logit equality requires `A ΔW=0`. Let Q span old row space, Z=`X−XQᵀQ`, and R span row space of Z. Minimum-norm changes have representation `ΔW=RᵀB` and new score change `F B`, `F=XRᵀ`. No assumption of unit row or weight norm. Rank and numerical singular threshold are recorded, including absolute floor relative to original coordinates to avoid treating floating cancellation as a new independent direction.

Solve `min 1/2 ||B||_F²` subject to `s_i,y−s_i,j + F_i(B_y−B_j)≥m_i` for **every** observed target y and every competing ordered token j≠y. EOS participates in first-content constraints as a competitor; it is a target only if supplied as a genuinely eventful terminal FIT row after an actually observed intended nonempty prefix (`earned_eos=True`). Any additional earned EOS row is joined with all existing first-content rows and re-solved from original anchored W under old equality, rather than sequentially accumulating increments or forcing tokens. Multiple desired content templates are solved simultaneously. Distinct target labels on exactly identical actual read rows are mathematically impossible, independent of weights/budget. Pairwise norm lower bound under old protection is `required margin gap /(√2 ||projected row difference||)` where applicable (no unit assumption).

Full V is never masked. Start with each row's actual strongest competitor; maintain set of pair inequalities and their participating target/competitor columns. The minimum Frobenius solution of this **relaxed** subproblem has zero coefficients on omitted columns because no included inequality involves them. Solve convex QP with feasibility LP and dual KKT; after each optimizer step evaluate all actual vocabulary scores, add deterministic strongest violated constraints per row, and repeat. If relaxed optimum satisfies all full-vocab inequalities, it is globally optimal in real coordinates for the declared guarded margins: omitted constraints have λ=0, omitted columns have zero gradient, and KKT extends to the full problem. The explicit workset bounds reject excessive cases rather than pretending approximate optimum. Floating numerical tolerances apply; report primal violation, stationarity, complementarity, gap.

Dual nonnegative multipliers give lower bound for the unguarded requested margins `sqrt(max(0,2*(h_requested·λ−.5||Hᵀλ||²)))`; if bound exceeds declared cap beyond tolerance, the full problem under that cap is impossible. A relaxed Farkas separator with residual norm `e=||Hᵀλ||` proves impossibility **within cap** only when `h_requested·λ > cap·e + tolerance`; do not label tiny nonzero numeric residual as exact unbounded contradiction. Exact row collision separately supplies unconditional proof. A guarded represented candidate may refuse under cap without proving unguarded infeasibility.

Separate target-column-only comparison freezes all non-target columns; strongest non-target per row is an exact compression in that restricted class. Its feasible optimum or budget refusal is not automatically global. Full-column workset includes relevant competing columns and may attain lower norm.

Original FP32 represented candidate is checked after cast: all protected old row score drift, full-vocab FIT margins (not top-k), Frobenius cap. For actual prospective panel `actual_fit.py` further reconstructs local native Torch FP32 W clone, exact A/B/P hashes, old per-row and batch score drift, ordered full-vocab argmax and actual margins; dumps only local sparse candidate columns with base SHA and FIT row hashes. Actual owner/source/event/trajectory receipt and held-exclusion protocol remain evaluator responsibility, not inferred from a matrix.

## Independent executable evidence

5/5 PASS, including 20 independent full-variable SLSQP oracle fixtures (3 simultaneous correlated rows, complete 6-column constraint enumeration, true full solution norm agreement ≤1e−5), 50,257-column fixture requiring competitor addition (target-only budget fails, full global feasible), exact contradictory same read rows, antipodal Farkas cap proof, explicit eventless/EOS metadata rejection, bounded workset refusal. These are synthetic mathematical tests, not native evidence.

## Actual prospective FIT capture seed 27561 source_chart

Local exact A/B/P snapshots and current `old_rows` 4 actual content/terminal EOS reads over two FIT wordings, `new_rows` 2 eventful actual first FIT decisions with observed teacher token 30623. Actual full ordered vocabulary 50,257. **No held rows accessed for solving**. Protected A full logits, exact FP64 blockwise stock A→B cap `.90999887796` (native FP32 telemetry `.909983456`).

| Metric | Value |
|---|---:|
| Protected rank / projected rank | 4 / 2 |
| Projected singular values | 1.45273994, .21594663 |
| New projected row norms | 1.06839600, 1.00777789 |
| Base new margins | −.84072405, −.81881403 |
| Target-only real min norm | .83296665 |
| Global guarded real min norm | **.62985852838** |
| Requested unguarded dual lower norm | .62985692870 |
| Represented FP32 native displacement | .62985852672 |
| Active columns | 30623, 47750, EOS50256 |
| Workset rounds / constraints | 2 / 4 |
| KKT primal / stationarity / complementarity / gap | 0 / 0 / 1.11e−9 / 2.31e−9 |
| Actual native static FIT margins | .0200018883, .0200018287 |
| Actual old per-row / batch full-vocab drift | 1.3113e−6 / 3.5763e−7 |

Sparse represented candidate passed actual Torch full-vocab static margins for both new first rows, all old logits within 2e−6, cap; candidate native SHA `16f32211cb99ea8dae10084c53952d35502d3b2768d40dc8e40491ee2468521f`. It is only an admitted **FIT-only candidate**, not evidence of native acquired speech. Actual physical evaluator receives local sparse candidate columns pinned to current A, old/new FIT row SHAs. If actual correct FIT prefix occurs but EOS does not, obtain actual terminal eventful rows and jointly re-solve from A before sealing; no held prompt may tune. The initial result saves ~24.4% norm relative to target-only restricted solution; no throughput/physiology claim.

Reproduce `python -m unittest -v`; actual `PYTHONPATH=/path/to/lane1beta-beta python actual_fit.py --capture local_capture.json --matrices local_ABP.pt --out actual_27561.json --candidate local_candidate.pt`. Keep large A/B/P matrices and candidate artifacts local, publish detached code and compact result only. Additional seeds and earned-EOS qualification pending.

## Paired actual consistent-route control seed27561

Same matched source protocol, two FIT wordings per source, actual separate stock consistent-route A/B/P matrices and old/new rows. Old rank4/projected rank2, singular `.828550865,.199177232`; null norms `.662518862,.535944832`, base margins `−.994669245,−.867118158`. At exact cap `.909458170`, first row alone requires improvement `1.014669245`, while any projector under protected old equality and Frobenius cap can supply at most `√2×.662518862×.90945817=.852110611`. **Global budget infeasibility before optimizer**, no sparse candidate issued. This actual paired evidence isolates source_chart's increased feasible read geometry; not merely improved target-only rule. `actual_27561_consistent.json`.

## Actual chart seed27561 native FIT and held, verified after seal

Native physical evaluator produced all four FIT dialogues correctly (two wordings per old/new, genuinely eventful content and EOS); the first-content candidate also covers earned terminal EOS without an additional fit. Independent `joint_fit_check.py` verifies original new prefix row hashes are unchanged; represented joint margins on new content/EOS in their actual observed order `[.0200020048,.1352664590,.0200020026,.1775184833]`. The ideal-vs-FP32 rounding bound per column norm ≤6.10e−8, EOS margin uncertainty ≤2.45e−7, far below EOS slack. Therefore the globally optimal first-content candidate also satisfies the added earned EOS constraints (within solver tolerance); by subset/superset optimum theorem same real optimum qualifies the joint fixed-row problem without re-solve. All eight actual FIT native score SHAs reproduced exactly from sparse candidate. Old FIT margins .19710088/.16070980 and .13990951/.21888101.

The sealed physical held panel: direct_margin 4/4 exact correct + natural EOS (old2/new2); A-projector, protected P, and matched direct sham old2/new0; B-native0. Independent `postseal_audit.py` reconstructs all eight held native ordered score SHAs exactly; all actual first read rows A-projector vs direct D unchanged bitwise (4/4). Within each source, two tested held wording first rows **bitwise identical** (distance0); cross-source difference1.052638806, rank2. Each held source's first-row SHA equals one of its own training wording FIT rows exactly (desired canonicalization of same named source, not unseen-source knowledge). Transfer coefficients sum≈1.0 for new held first rows and≈0 for old; new held margin A−.81881392→D+.02000183, EOS .10680860→.17751831; old held .13990998→.13990951. Compare Y454 noncanonical wording transfer ~.04266. This post-seal audit changes no candidate and is not a new held tuning loop. `joint_27561.json`, `postseal_27561.json` retain exact source/row/score receipts and geometry. No claim beyond tested source identities, wordings, and owner yet.

## Second chart seed27563 prospective actual FIT solution

Old rank4/projected2, projected singular1.698868609,.194703913, z norms1.237567607,1.180038381, base margins−.749699232/−.758472856. Global guarded min norm `.502969524` vs restricted target-only `.659702996`, exact stock cap `.909885305`. KKT gap8.80e−12, two rounds/four constraints; three active columns30623/47750/50256. Actual represented full-vocab margins .045509934/.020002306, target47750 both, old per-row drift1.4305e−6. Prospective candidate native SHA `967cabbc405368c2c0cd024ed1a89aadd0dd80586e01997b2a335b52ffb972d0`. Physical evaluation pending; `actual_27563.json`.

Seed27563 physical FIT complete old2/new2 natural EOS. Independent earned-EOS joint certificate `joint_27563.json`: first new rows exactly original, represented guarded content/EOS margins `.045509724/.035476571` and `.0200020003/.039322031`, all full-vocab native FIT score receipts exact. Conservative ideal rounding margin bound2.34e−7, EOS slack >.015; original global first-content optimum remains feasible for the joint superset, so no additional fitting required. Held panel pending at this checkpoint.

For seed27561 matched stock consistent post-seal held A-projector geometry: same-source two wording distances1.187349/.841856, cross-source closest .241843, rank4; source_chart within-source 0/0 bitwise, cross-source all1.052639, rank2. `consistent_27561_geometry.json`. This is actual representation geometry, not only HKB routing output. Qualification still must ensure source canonicalization does not erase distinct predicate/context/time/direction queries of the same source; test explicit counterfactual relations and source ambiguity separately before expanding scope.

Seed27563 sealed physical held panel direct 4/4 correct natural EOS, matched sham old2/new0; independent 8/8 held ordered score SHAs exact, A/D first rows4/4 bitwise unchanged. New held two wordings bitwise identical distance0, old wording drift3.28e−8 (FP32), cross-source distance1.32713; new transfer sum≈1 and first margin−.74969947→+.04550993, earned EOS−.03540814→+.03547633. Old transfer≈0. `postseal_27563.json`. Two independent owners now demonstrate source-stable wording on these two known source identities each, not unseen-source knowledge acquisition.

## Third chart seed27567 prospective FIT and earned EOS

Old rank4/projected2, projected singular1.565855705,.179714243, z norms1.133091362/1.095584439, base margins−.568807998/−.554796432. Global norm `.428209448` vs target-only `.526038065`, exact cap `.919955561`; one relaxed round/two constraints, KKT gap0. Actual represented FP32 first margins .020001948/.020002306 target36505 both, old per-row drift1.1325e−6. Native candidate SHA `22621a25c425649dc4c11674b1678c372419dca649ab2ab6ea7d787fa3fb4469`. Both old/new actual native FIT complete; same global first optimum jointly feasible (prefix rows exact, four represented new content/EOS [.020001994,.081901320,.020001995,.088492705], conservative EOS rounding margin bound2.264e−7). All three native source_chart owners prospectively admitted under actual stock cap and both known-source FIT wordings complete with natural EOS. Held third pending at this checkpoint. `actual_27567.json`, `joint_27567.json`.

Paired seed27563 stock consistent-route proof: actual old rank4/projected2, z norms .519771606/.512971721, base margins−1.01486233/−.95636478. First required increase1.03486233 > any-column reachable .67638851 under exact cap .92017127. **Global budget infeasibility before QP**, no candidate. Same-seed chart global guarded norm .502969524 under .909885305. `actual_27563_consistent.json`.

## Replicated source_chart held evaluation (three fresh native owners)

All three `direct_margin` held evaluations complete **12/12 exact correct with natural EOS** (six old and six new source wording cases). B-native0/12. Both A-projector and protected P and matched direct sham6/12 old only; all six new held cases fail in those controls. This is a fixed, same-owner, stock-cap bounded actual native R&D result on tested known source identities, not open semantic generalization or unseen-source acquisition. No held selection or tuning; all first candidates fixed by FIT and all three passed earned EOS joint check without an extra fit.

Independent post-seal audit of third owner 27567: 8/8 held whole-ordered-vocabulary score SHAs reproduced exactly from sparse candidate. A/D first rows 4/4 bitwise identical; both within-source held wording pairs bitwise identical (distance0), cross-source distance1.212225744, rank2. New held transfer coefficients sum≈1 and first margin A−.568808198→D+.020001948, natural EOS+.081901491; old transfer≈0 and old content .190721273→.190720677. `postseal_27567.json`.

Across three chart owners the global sparse workset solution uses only three target/active competitor columns, one or two constraint-generation rounds. Norm reduction vs target-only restricted solution: 24.38%, 23.76%, 18.60% (mean22.25%). Actual global candidate uses 69.22%,55.28%,46.55% of respective stock cap. All 24 held native raw score SHAs independently reproduced, all 12 held first rows bitwise identical between A-projector and D. First held same-source distances 0/0 (27561), 3.28e−8/0 (27563), 0/0 (27567); cross-source distances1.05264,1.32713,1.21223. Thus source-stable wording is repeated physically observed geometry, not a single lucky projector or threshold. Remaining limits: chart relies on source-qualified known address and canonicalization; distinct relation/context/time within a source and unknown/ambiguous source remain separate required controls; no autonomous source discovery or native ZAP feedback demonstrated by this particular panel. Third paired stock consistent capture underway.
