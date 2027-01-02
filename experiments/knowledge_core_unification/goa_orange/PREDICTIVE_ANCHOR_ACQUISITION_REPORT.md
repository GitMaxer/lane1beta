# CSA26 — query-source-conditioned A-optimal anchor acquisition

**Decision: promising bounded option when query source geometry already observed, especially the 20-anchor WISDM cohort; no serving default.** Fixed source-only D-opt/farthest/full remain strong controls. This does not discover common entities or fact truth, and does not tune stopping thresholds from CSA25. No target label, HELD context label, graph search, native change, or HKB write.

## Geometry and contract

Given exact common-entity source coordinates `z_i=[1,x_i]`, normalized using group-weighted observed FIT source candidate moments, and actual observed query source vectors `q_j` in the same normalization, form `C=mean(q_j q_jᵀ)`. A-opt conditional predictive variance proxy is `J=tr(C G⁻¹)` with `G=.1 I+Σ z_i z_iᵀ`. Exact one-step decrease by selecting `z` is `uᵀ C u/(1+zᵀu)`, `u=G⁻¹z`. Greedy maximize only over currently least represented available FIT source witness groups, same quota as CSA24. Independently solve final SPD information matrix against query vectors and verify sum of marginal decreases equals actual trace reduction. Direct inverse greedy oracle test covers each step. A-opt uses query vectors, not query actor labels or activity/transition labels. Repeated query coordinates can weight the query distribution but are not independent factual evidence votes. This is transductive query-local design given observed inputs, not an inductive promise for new unknown query populations. The fit itself remains ordinary selected-row ridge with FIT-group CV; fixed `.1` information regularization is not fitted noise variance nor exact covariance of the selected ridge model. Greedy one-step objective does not globally minimize final trace.

HKB interface `ObservedSourceQuery(anchor, source_packet)` has no target packet. Query must be exact source packet/anchor association, distinct from FIT/CAL common entities, and current observed source receipt. Source region retrieved once, query source geometry charged as part of source read. Existing HKB selected target identity and canonical query validation retained; wrong selected target exact association rejects without replacement. Source query revocation rejects before any target read; selected target revision leaves same source-only plan and fails exact target association without retry. Actual current rank-limited support uses existing strict HKB alignment and downstream current qualification; unknown orthogonal target complement not filled. No map truth or runtime authority.

## Real datasets / held audit

Two independent physical datasets: WISDM UCI 507 pinned descriptor archive (same coarse participant/activity match between devices, not exact synchronization or causal data) with six **new preregistered** seeds 11003/11027/11047/11057/11071/11087, two directions, 10 FIT / five CAL /16 HELD actors in each split, 12 known /six held activities. HAPT official raw archive SHA `4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09`, six new seeds 11113/11117/11119/11131/11149/11159, 12 FIT /seven CAL /10 HELD participants, four known /two held transition edges. HAPT actual before→after static gravity direction, paired same event from actual sensor records; no motion/gyro used and no fabricated transition. All actor partitions disjoint within each split; repeated participants across different splits are not iid. HAPT tests a pooled geometry across transitions without handing transition labels to either acquisition or learned ridge map. Independent physical dataset is a harder transfer check.

900 arm/context result rows from18 split×direction cases. Target FIT and CAL/HELD files physically separate from source NPZ; query source-only vectors passed to planner, target labels not. Before any target read commit all selected source indices; read actual selected target rows only, fit using participant-group CV with fold-local source and target normalization, then commit all predicted CAL/HELD values before opening their target files. Common independent CAL evaluation scale and ≥5% gain vs FIT mean, one pass, no CAL retry. HAPT additionally requires max CAL angular error ≤30° for actual orientation qualification. All controls same FIT target budget and group quota: D-opt, standardized farthest, caller prefix, five balanced random draws, full strong ridge contiguous target read. Full mean baseline in every candidate calibration. Full data file hashes verified in audit, not charged as sparse service savings. No outcome-driven retuning.

### WISDM

Held diagnostic RMS, mean across split panels with known / held-new activity. Random is mean of five draws per panel, not best held draw. Quality under matched target count; no native/fact claim.

|Device/source|Target budget|Query A-opt|D-opt|Farthest|Uniform balanced|Prefix|Full|
|---|---:|---:|---:|---:|---:|---:|---:|
|phone|10|1.040 / 1.035|1.059 / 1.138|1.005 / 1.028|1.352 / 1.550|1.499 / 1.623|.954 / .981|
|phone|20|.959 / .986|.978 / 1.038|.975 / 1.022|1.005 / 1.089|1.167 / 1.126|same|
|phone|40|.978 / .999|.975 / .992|.986 / .995|.961 / 1.053|1.032 / 1.020|same|
|watch|10|.948 / 1.215|.919 / 1.220|.992 / 1.275|1.022 / 1.208|2.049 / 2.058|.814 / 1.105|
|watch|20|.859 / 1.140|.851 / 1.219|.865 / 1.194|.926 / 1.157|1.321 / 1.288|same|
|watch|40|.835 / 1.153|.833 / 1.169|.829 / 1.131|.853 / 1.147|.983 / 1.038|same|

At20 FIT targets, A-opt held-new RMS improves vs D-opt in 6/6 phone and 5/6 watch splits, and versus farthest in the same counts: mean −5.0% /−6.5% vs D-opt, −3.5% /−4.5% vs farthest. Independent CAL qualification phone6/6 vs D-opt5/6/farthest5/6, watch4/6 vs D-opt4/6/farthest5/6. Full known/held strongest overall, and farthest/prefix/random win other budget cohorts. A-opt does not establish a generic better geometry. Notably greedy A-opt final trace beats D-opt only2/6 phone and1/6 watch at20; overall across48 paired budget/split/dataset cases, trace lower19/48 and regularized condition lower33/48. A-opt proxy quality and real target prediction not equivalent. Exact greedy descent is a local criterion, not global optimum.

### HAPT

|Targets|A-opt known / held-new RMS; angular error|D-opt|Farthest|Uniform balanced|Full|
|---:|---:|---:|---:|---:|---:|
|12|.813 / 1.297; 25.83° / 50.22°|.818 / 1.383; 25.63° / 53.54°|.787 / 1.329;25.26° / 52.14°|.834 / 1.335;26.17° / 51.85°|.756 / 1.297;24.28° / 51.87°|
|24|.770 / 1.311;24.50° / 51.70°|.774 / 1.337;24.43° / 52.82°|.779 / 1.299;24.83° / 50.92°|.767 / 1.296;24.96° / 51.70°|same|

12-target A-opt lower held-new RMS than D-opt in5/6 splits; independent numeric CAL mean-gain gate6/6 vs D-opt3/6. **Actual 30° angular CAL gate fails all arms, including full:** zero qualified orientation claims. Pooled unseen transition not recovered; do not let normalized numeric gain replace physical angular criterion. This is an informative negative beyond WISDM.

### Cost

WISDM20 target rows1,920 B vs average full118.17 rows11,344B; common CAL8,528B. Query source scan mean280.83 rows26,960 B plus FIT source candidate mean11,344 B. HAPT12 target rows288 B vs full48 rows1,152 B; common CAL1,008 B, query source60 rows1,440 B. These are numeric volume only; source file setup and all source FIT/CAL/query arrays counted. Query source cost is necessary for query-conditioned planning (also eventually used by inference in all arms), not hidden free information. Real query source not needed by control *acquisition*, though trace diagnostic evaluated for all. A-opt planner median WISDM20~6ms vs D-opt~7ms including extra query trace diagnostic, farthest~3.6ms; no speed claim because controls can omit diagnostic and full planner unnecessary. Sparse target row calls20 vs full contiguous call1; target volume saving not measured service latency. Main fit time and source setup included. No smaller map parameter count.

## Actual HKB controlled query-local patches

4 seeds × widths4/8 × query bias along first/last axis =16 owners,240 actual arms. Separate held source patch actually observed from verified typed HKB packets; FIT/CAL source and target coordinates unaffected by query bias. Full 48 source setup reads +48 fresh source reads, including 12 actual query source receipts (~16.8KB width4/~19.5KB width8, part of ~67.1/77.6KB current source receipts), explicit numeric and receipt bytes counted, then only budget10/20/30 FIT +6 CAL target reads. Strict rank2; unknown complement2/6. At width4 all approaches qualify; no unique recovery benefit. At width8 budget10 A-opt query trace5.887 vs D-opt16.467 (−64.3%), both8/8 CAL qualified and96/96 held projected correct; projected error .0046 vs .0044, so trace reduction not translated into prediction advantage. At width8 budget20 A-opt8/8 CAL qualified versus D-opt/farthest/prefix6/8 and random18/24; held projected96/96 vs72/96 for D-opt, no unknown complement fill; successful conditional errors .0041 vs .0046. Full8/8. Actual source queries, role and target association exact; no writes during serving. This is authored geometry, not language proof. Direct 12 held target queries alone cheaper than the atlas acquisition + current projection when target facts already accessible; reserve for genuinely expensive target acquisition and pre-observed source views.

## Reproduction

```
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_predictive_anchor_acquisition --wisdm /path/to/atlas-descriptors.json --hapt /path/to/hapt.zip --shards /path/to/goa-predictive-acquisition
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_hkb_predictive_anchor_acquisition
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_predictive_anchor_acquisition
```

Compressed outputs preserve exact choices, query design objective, target read costs, numerical/physical gates, source/target prediction commitments. New source-only query design is useful for targeted acquisition where query vectors already observed and target reads genuinely scarce; retain D-opt/farthest/full and report failed physical qualification. No claim of natural-language semantics or native organism gain.
