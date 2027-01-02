# Resource-rational, pessimistic next-computation selection (negative)

## Primary research and applicability

* Russell & Wefald (1991), [Principles of metareasoning](https://doi.org/10.1016/0004-3702(91)90015-C): derive computation utility from its effect on the object-level decision, not internal activity. Here the object-level decision is whether an actual current independently replayed conditional question tree meets the caller's ambiguity threshold. A visited node is not reward.
* Callaway, Gul, Krueger, Griffiths & Lieder (UAI 2018), [Learning to select computations](https://www.auai.org/uai2018/proceedings/papers/269.pdf): metalevel MDP and Bayesian metalevel policy search approximate computation value using myopic/perfect-information bounds and account for overhead. Here no calibrated stochastic transition model exists and the complete state is not a Bayesian belief about candidate identity. We use measured one-step paired outcomes, not claim BMPS, full MDP optimality or probabilistic truth.
* Kazerouni et al. (NeurIPS 2017), [Conservative Contextual Linear Bandits](https://papers.nips.cc/paper_files/paper/2017/hash/bdc4626aa1d1df8e14d80d345b2a442d-Abstract.html): a baseline action is retained unless confidence-region downside meets a cumulative safety condition. Linear realizability, sub-Gaussian reward model, known baseline or separately estimated baseline, and online interacting setup are not established in GOA. Adapt only the fallback principle; strict per-subgroup threshold coverage and utility gates, not CLUCB's theorem.
* Wang, Krishnamurthy & Slivkins (AISTATS 2024), [Oracle-Efficient Pessimism](https://proceedings.mlr.press/v238/wang24a.html): variance-aware offline policy optimization penalizes unsupported policies; guarantees rely on assumptions such as independent logged samples, known action propensities and support. Our actual controlled same-prefix paired STOP/REFINE observations avoid counterfactual logging ambiguity, but repeated cases within owner are correlated and held topology shift breaks exchangeability. Use owner-group aggregation, conservative uncertainty bounds and independent gate, no claimed transfer guarantee or implementation of their CSC reduction.

## Explicit contract and preregistration

One comparable caller objective: an independently verified conditional
clarification tree of requested max depth with worst remaining candidate
count <= declared target. Partial qualified tree does not count as threshold
success, identity, HKB proof or fact. Utility U=1[threshold met]−.25 work/cap
(synthetic declared resource value only). Static strong one-shot greedy and
bounded exact; same-current menu reuse cascade greedy→exact with prefix caps
1/3,1/2,2/3; analytical same-call stop impossibility bound. A learned stop
can only replace the remaining exact computation after an actual qualified
greedy prefix misses target; unsupported cases use exact. Actual current
candidate screening, typed menu, independent actual tree replay and all costs
charged. No new geometry or memory.

Analytical lower bound: candidates with identical membership across all
authorized observed response branches and identical wildcard positions form
an inseparable group. For every allowed question and observed branch, either
all such candidates survive or none do. Starting from the full verified
selected batch, induction gives a branch retaining the entire group at
every depth (or no informative split). Largest group size is a minimax
ambiguity lower bound, independent of hidden graph or global identity.
Construct only temporary signatures from already authorized partitions,
charge all scans; bounded incomplete bound=0, no stop claim. Tested against
independent exhaustive actual HKB oracle across generated families.
If lower bound > target, current accepted threshold impossible; retain
verified partial tree, no false threshold success.

Fresh FIT48 synthetic owner groups×6 families×3 caps=864 actual cases,
CAL/GATE/HELD12 groups each×6×3=216. Caps16384/32768/65536, depth2/3,
target1/2, held novel many roles/multivalue/different head and sizes.
No held tuning. Four predefined bins based only on observed miss gap
(worst-target ≥2) and residual cap (<1/3). Group-level event = any witnessed
qualification gain from exact refine after actual qualified greedy miss.
Group-level mean charged incremental cost normalized by cap. For each bin,
m groups, s positive events, one-sided exact Clopper–Pearson UCB p+, and
Hoeffding lower cost C−=max(0, mean−sqrt(log(1/alpha)/(2m))), alpha=.05/8
(Bonferroni four bins×two bounds). Conservative VOC upper = p+−.25 C−.
A learned STOP needs p+≤.10 AND VOC upper<0, then no CAL per-owner/family/
cap/target/depth coverage or utility regression and aggregate improvement
vs strongest static, before independent gate/held. Confidence is conditional
on independent exchangeable owner-level synthetic samples; no assertion
these represent production traffic or any physiology. No stop if zero
support. No deployment model fee if empty.

## Results

| split | strong one-shot exact accepted/qualified/work/U | best staged 2/3 accepted/qualified/work/U | analytical half accepted/qualified/work/U |
|---|---:|---:|---:|
| FIT |303/656/15309340/172.08|280/576/15784729/144.82|219/432/16209308/80.34|
| CAL |77/164/3827261/44.28|70/144/3948735/36.19|55/108/4051339/20.35|
| GATE |73/164/3831620/40.23|68/144/3950814/34.19|54/108/4055512/19.32|
| HELD |94/144/4527326/56.87|80/124/4678949/41.84|59/88/4739422/20.32|

Analytical half vs same split ordinary half preserves acceptance and
qualified counts on all splits; saves 87,106 / 21,967 / 25,528 /15,946
work respectively, but staged approach remains much inferior strongest
one-shot exact. Do not select analytical staged as default.

FIT observed bins:
* missed by one, sufficient remainder: 48/48 owner groups actual gain,
  mean additional work/cap .023454, p+ 1, VOC upper1.
* missed by >=2, sufficient remainder: 0/8 actual gain, cost .029312,
  p+ .469745, cost lower0, VOC upper .469745.
* both low remainder bins no qualified observed support.
Zero safe stop bins. Even all-zero 48-group bin would narrowly fail .10
risk bound at alpha=.00625 (need 49); here the zero-gain bin only has 8
groups, and estimated refine cost is tiny relative to possible success.
At observed .029 normalized cost, even ignoring cost uncertainty, you'd
need roughly 700 zero-success independent groups to bound risk below
.25×.029. Strongest one-shot dominates staged repeat; collecting yet more
synthetic data for this context is not justified. Shadow actual dispatch
16,211,024 work, declared fit group math1,052 work; not free. No challenger
run or activated model. Five tests pass exact risk UCB, owner rather than
row counts, actual analytical lower bound vs oracle, full caps and no
fake success. Offline scientific result, not production/native activation.

Source pin 5be5044e4956d447d40ef78d7ba2c6db9d25676752b619fd14c6d9890ee27c62.
Raw pessimistic_clarification_metrics.json. Actual HKB pinned core SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.

Package integration: relative imports only for common exact type identity, no benchmark protocol/decision changes. Original raw pins retained.
- benchmark_pessimistic_clarification.py: original scratch SHA 5be5044e4956d447d40ef78d7ba2c6db9d25676752b619fd14c6d9890ee27c62, integrated package SHA ea95fc8e10ac69482e263e7cc3cac0db1717152b0af433c52ec5960a6cfcaadc
- test_pessimistic_clarification.py: original scratch SHA 93130d112966e0c5a695a52cbf3f0355b1b7a07f786792e57014a79c817cc1f3, integrated package SHA c3b4b1e1ebdff6a50bc1774d884adc13ddd565f5c9b4e468be517e35586326d9
