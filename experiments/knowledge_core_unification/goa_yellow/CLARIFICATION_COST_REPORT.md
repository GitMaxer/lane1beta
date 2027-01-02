# Shadow cost-to-qualify calibration for one exact operation

## Applicability and protocol

Primary source: Lei, G'Sell, Rinaldo, Tibshirani & Wasserman (2018),
[Distribution-Free Predictive Inference for Regression](https://arxiv.org/abs/1604.04173).
Split conformal separates model fitting from residual rank calibration;
finite-sample rank guarantee assumes exchangeability. For grouped data,
[Distribution-free inference with hierarchical data](https://arxiv.org/abs/2306.06342)
shows that repeated measurements need explicit hierarchical exchangeability.
Our conservative owner-group max residual gives simultaneous upper cost
coverage for a new group within a declared shape bucket only if the
owner-bucket samples are exchangeable; not a hard per-case guarantee, not a
claim of production/shift coverage, and not that paper's full hierarchical
method. Held regime is intentionally shifted and evaluated separately.

Exactly one operation: current HKB bounded_exact conditional clarification
at caller-declared maximum depth; actual independently replayed complete
tree + equal independently exhaustive minimax oracle, whether informative
or not. No threshold/answer truth, physiology, candidate identity, learned
operator choice, or reward from visits. Cost target = observed actual
metered work at reference cap 131072, separately rerun exactly at that
work and require same tree+work. Also observed cap grid 8192,16384,32768,
65536,131072; preserve any success→failure or tree/work instability;
unresolved reference or unstable measured label means +infinite calibration
residual, never imputed finite exact cost or claimed monotonicity.

FIT and CAL each24 distinct synthetic owner groups×6 families=144 queries;
GATE/HELD each12×6=72; 432 total. Fresh owner seeds 369101..369124,
369401..369424, 369701..369712, 370001..370012. Larger and novel held
multivalue/different head/mixed/trap topology. Three independent pooled
caps32768,65536,131072 per owner six explicit requests, fixed caller order
rotated by owner before outcomes; unused grant returned. No shared facts or
operator change. Fit 5-parameter cheap log-cost ridge on declared batch
length, authorized menu length, depth, declared source filter fraction
only. Strong deterministic shape comparator uses 128B+24BM+8M^depth,
scaled by FIT median observed cost/shape. No hidden selected count, slot
count, fact or family feature. Both predictions upper-calibrated identically
on group max log(actual/pred) residual for compact/extended predefined
declared shape buckets. Rank ceil((m+1)*.9), infinity when unsupported or
rank includes unresolved reference. Any predicted bound beyond reference
abstains. All feature and solver work charged; inference mean ~49
work for model vs10 shape. Disabled regime has no numerical predictor
fee; fair grant fallback, never an epistemic refusal. Offline fit declared
18836 work, CAL9888, plus actual collection and all predicted-cap replay
work below. No deployment.

## Actual measured cost and coverage

All432 references and exact-cost replays complete; zero grid regression.
No actual reference censor in this panel (separate adversarial unit tests
verify two censored owner groups at rank23/24 force infinity, repeated rows
one group cannot certify). FIT/CAL/GATE/HELD actual grid work
12,484,650 /12,481,568 /6,239,091 /7,580,940; measured-cost rerun work
3,034,772 /3,033,848 /1,516,296 /1,977,179. HELD no query complete
at16384 while GATE20/72. Each CAL bucket has24 independent synthetic
groups, rank23. Model log upper residual .060678 compact/.015055 extended;
shape .166758/−.408871. These are frozen before GATE/HELD.

| split | model actual completion at predicted grant / finite / all queries | model owner-bucket all finite-covered / finite owner-buckets | shape actual complete / finite / all |
|---|---:|---:|---:|
| CAL |142/144/144|46/48|131/132/144|
| GATE |72/72/72|24/24|65/66/72|
| HELD |50/72/72|10/24|19/66/72|

The owner-bucket denominator counts separate buckets from same owner,
not independent owners. Held extended model24/44 coverage and 0/12
all-covered owner groups; compact26/28 and10/12. Model held undergrant
23,337 measured units, overgrant36,300; static shape held undergrant
464,871 among finite predictions and overgrant49,037, six abstentions.
In familiar GATE model reduces total overgrant 163,259→76,206 vs
shape and qualifies72 vs65, but shape had six abstentions. Actual model
direct trial work1,516,296 +3,552 feature; no savings from overgrant
reduction directly because unused budget is not spent. Held prediction
is materially undercalibrated despite superior shape comparator.

## Consequence for real pooled grants (qualified outputs/work)

| split/cap per owner | full remaining | fair | model upper | shape upper |
|---|---:|---:|---:|---:|
| CAL32768 |24/786224|0/785560|23/785853|24/785768|
| CAL65536 |60/1572618|0/1572106|62/1572008|64/1572056|
| CAL131072 |142/3033749|108/2866488|139/3039373|134/2997144|
| GATE32768 |12/393120|0/392794|12/392833|12/392938|
| GATE65536 |30/786261|0/786060|32/785946|32/786082|
| GATE131072 |72/1516296|54/1432178|72/1519848|67/1497511|
| HELD32768 |8/393106|0/392768|12/392731|4/392869|
| HELD65536 |24/786370|0/786120|18/786106|7/786060|
| HELD131072 |50/1572683|28/1552178|34/1572495|21/1459183|

All costs include feature fees; fixed grant and shape-proportional
controls also in raw metrics. Aggregate CAL model224 vs full226 outputs,
GATE116 vs114, shifted HELD64 vs82. Hard cap holds, but operational
certified output noninferiority fails. Larger grant itself not work:
full remaining has high allocation slack yet releases unused actual
work, avoiding predictive undergrant in shifted regime. No fit or
calibration retuning from held; cost predictor useful offline familiar
workload diagnostic only, not a trusted hard bound or active budget
selector. Prefer exact hard metering with conservative static grant and
explicit caller caps; stop additional model attempts on this task.

5/5 tests actual reference work replay, tiny cap, pooled all fees,
declared features only, group censor and independent group count.
Benchmark source pin f0806d0407777a80ed56aea44e359166708b546ed4e55aca85c347408920f30f.
Raw clarification_cost_metrics.json. Actual HKB pinned core SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.

Package integration: relative imports only for common exact type identity, no benchmark protocol/decision changes. Original raw pins retained.
- benchmark_clarification_cost.py: original scratch SHA f0806d0407777a80ed56aea44e359166708b546ed4e55aca85c347408920f30f, integrated package SHA 77c932d72c191cabe213c240673170edadeea7fdf094abb980f7dee360b97b1b
- test_clarification_cost.py: original scratch SHA d40c801edb80e4ce2dc28281c616e09db8b3b786d56318219f5af79bdc031584, integrated package SHA 25c94ed8bb7a73d6b68338f0d48374dd13aa73be0b4b35d17a2f7e046d5d4c30
