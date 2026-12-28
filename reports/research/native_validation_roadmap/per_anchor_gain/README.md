# Per-anchor basal gain feasibility: exact source alias certificate

**Negative for this observed fixture; do not activate or schedule expensive learning on this basis.** Detached analysis of two previously executed real basal content writers, not another native training run. No runtime, inference, default, main, device, private checkpoint, or owner change.

Baseline: [592a0134a5758ec39f599abcffb25c2ee0231e84](https://github.com/GitMaxer/lane1beta/tree/592a0134a5758ec39f599abcffb25c2ee0231e84/reports/research/native_basal_row_gain), actual seed 71, 4×256 native public BPE fixture. The earlier experiment captured actual immediate basal matrix writes, native gains, preceding shield attenuation, four train content anchors, and separate EOS anchors. It recorded exact local full writer+shield stock replay, physical-frame parity, and rollback. A's free generation refused (SLL not learned); never recast as old speech retention.

Fetched precisely the published [receipt archive](https://github.com/GitMaxer/lane1beta/blob/592a0134a5758ec39f599abcffb25c2ee0231e84/reports/research/native_basal_row_gain/receipts.tar.gz): archive SHA256 `831e9b9100073cf2ba6bdb539d9d7ae38a2558e925f9ee4539651840d0f2fc7f`. Its final `lane-basal-r71-v5.jsonl` member SHA256 `cd7a39e5fc3c591c0ef9b05770c703ec2d31f9916a3ee506e6e5f92af083a0fd`, 307,486 bytes, verified exactly equal to the existing isolated CPU receipt. The probe refuses different raw bytes. Read archive in memory; no protected checkpoint or reconstructed missing read. Both writer source hashes checked against the baseline checkout `30bda21e216b1053e730d6742d43dbf687bda868`. Prior code and raw before/after scores are read-only.

## 1. Replace aggregate limit by four separate train-anchor constraints

Using the actual 32 nonzero B NMDA rows, captured FP32 drive d_B, old A content drives d_Aj, native gain a, and preceding attenuation h (promoted to FP64 for coefficients), define:
```
b_i = d_Bi² a_i h_i
c_ji = d_Aji d_Bi a_i h_i
max b·g,  0≤g_i≤1,  C_j g ≤ f Σ_i C_ji for j = A0,A1,A2,A3
```
The fixed fractions f∈{0,.01,.05,.10,.25,.50,1} are the same as the prior report; no heldout or rank tuning. Each individual constraint limits that old anchor's projected coefficient in the actual B error direction, not its categorical rank. EOS positions are not optimized and no new decoder is used. Sparse old support missing from an actual complete recorded 32-row drive is zero under the original writer's `nonzero(d_nmda)` definition. Both printed original benefit vector b and original weighted aggregate c=(α·A)⊙d_B⊙a⊙h independently reproduced exactly in FP64 with the captured arrays.

## 2. Structural result: exact input collisions limit the objective

On both actual writer receipts the new input equals one old conflicting content input, not merely a high cosine:

| New actual writer / target ID | Conflicting old anchor / target ID | Full actual support and d values | Actual q_sha |
|---|---|---|---|
| B0 orange / 10912 | A1 yellow / 7872 | identical all 32 rows | f2e4fca2dc926729fa93278d7af15cbfd823c114700fd0b6107d8e81f28b10c4 |
| B1 purple / 14032 | A2 green / 4077 | identical all 32 rows | ec9f1b4d31f007757cb49a25badcc6bc1898ff799e399db1a137db44b2232964 |

For the corresponding anchor C_j=b elementwise (including represented FP64 coefficients). The constraint itself forces b·g≤f∑b. Uniform g_i=f is exactly feasible for **every** C_j row and attains that bound. The primal and dual certificates use exact rational arithmetic on each represented FP64 coefficient: choose dual multiplier 1 on an identical C_j=b, 0 on all others and 0 on all upper bounds. Thus optimum retains exactly f of stock benefit, for all seven budgets and both actual writers. No arbitrary nonunique completion used to claim a benefit; uniform is a deterministic canonical optimum. Two unused cost rows per case have zero cost; the aliased anchor has strictly positive cost on all 32 benefit-positive rows. No positive B benefit at zero individual budget in these two cases.

The actual archived fixed basal read logits of each conflicting pair are identical before and after **all 14/14 prior arms per writer (28/28 pairs)**. Both cannot have a distinct unique rank-1 target on that same fixed read under a common matrix, regardless of row selection; this does not assert a global inability of dynamic Ziwago to disambiguate these or other inputs via a changed representation. It specifically exposes the source identity loss at this local writer/read. The local matrix update is not the first place to try to manufacture discriminating information.

Independent normalized numerical HiGHS LP (SciPy 1.17.0; 14 solved arms) matches certificate: max reported normalized primal and dual violations 0, max absolute primal/dual gap 1.11e−16; nonnegative dual residual repair recorded. Numerically chosen optima may be nonunique; no rank claim from those arbitrary allocations. Numerical floating tolerance is kept separate from the represented-coefficient exact alias proof.

## 3. Aggregate advantage disappears

| Budget f | B0 prior aggregate optimum / per-anchor optimum | B1 prior aggregate optimum / per-anchor optimum |
|---:|---:|---:|
| 0% | 0 / 0% | 0 / 0% |
| 1% | 1.1972 / 1% | 1.0989 / 1% |
| 5% | 5.9862 / 5% | 5.4946 / 5% |
| 10% | 11.9724 / 10% | 10.9892 / 10% |
| 25% | 29.9311 / 25% | 27.4730 / 25% |
| 50% | 59.8621 / 50% | 54.9459 / 50% |
| 100% | 100 / 100% | 100 / 100% |

All 10/10 interior aggregate cases violate the corresponding individual aliased anchor limit and leave the other nonzero anchor cost unused. At 10% B0 the earlier aggregate arm improved local B0 rank 2→1 while worsening A1 rank1→2. The canonical per-anchor optimum is the previous actual global comparator: B0 stays rank2 and all four A ranks remain1. At 25% the B0 global/individual-projected optimum also worsens A0 and A1 ranks (two old errors versus aggregate one's A1), although it complies with analytic projected limits; B1 both arms worsen A2. Individual projected budgets themselves do **not** certify old identity retention or even fixed basal rank. Actual prior per-arm ranks and projected costs are retained; no heldout speech claim.

## 4. FP32 represented immediate row arithmetic

[Native local writer](https://github.com/GitMaxer/lane1beta/blob/30bda21e216b1053e730d6742d43dbf687bda868/ziwago/cognition/language/parts/regulators.py#L52-L71) and [shield application](https://github.com/GitMaxer/lane1beta/blob/30bda21e216b1053e730d6742d43dbf687bda868/ziwago/cortex/next16_core.py#L637-L656) show FP32 order outer(d,error) × actual scale × (native gain × multiplier) × preceding attenuation, followed by index_add_ on unique actual rows. Reproduce this **compact immediate active-row arithmetic only** using the stored actual `stock_before_active_rows`, d, error, native gain, scale, attenuation. All-one reconstruction byte-identical to both archived stock-after matrices; all-zero unchanged. This verifies local row rounding, not a reconstruction of omitted full W, shield history, other writers, full organism or full score computation.

Canonical uniform's FP32 multipliers are byte-identical to previous actual global comparator; projected costs from rounded compact deltas match its previously measured native local writer values within 2e−17. Maximum actual relative excess above nominal analytic per-anchor fraction 3.78e−9 from FP32 rounding (among 14 canonical arms), explicitly not an exact realized constraint guarantee. Fixed basal rank outcomes are taken **only** from the exact published actual global comparator matching those multipliers; no reconstructed logits from partial W, no inferred candidate speech outcome. The arbitrary other LP optimum is not rounded/rank-scored. Later core/Fisher/bank/CA3 and learned EOS are excluded.

## 5. Decision

No analytic reason to prefer per-anchor gain optimization over uniform gain in these two source-collision examples. Prior apparent advantage was entirely bought by allowing additional harm to the conflicting anchor. Do not spend extended B learning or activate based on this evidence. First validate source chronology and distinguish query/address/drive identities prospectively across actual acquired A and B paired families. Only separately acquired, distinct source representations can test whether individual bounds become useful beyond this fixture. Inference must not manufacture identity by using target labels or storing an old answer.

## Reproduce / tests

Use exact published baseline `receipts.tar.gz` and extract the v5 member to a new temporary file or pipe directly. Run in repository root with Torch 2.16.0+cpu, SciPy 1.17.0, one CPU thread and exact native writer file hashes. No dependency added to active project. In read-only isolated cloud we executed the exact published Python source in memory and used the exact prior checkout.
```bash
P=reports/research/native_validation_roadmap/per_anchor_gain
tar -xOf /path/to/receipts.tar.gz lane-basal-r71-v5.jsonl | OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B "$P/per_anchor_gain.py" - --repo-root . > new-results.jsonl
# For tests use the exact member in a temporary local path.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PER_ANCHOR_RAW_RECEIPT=/tmp/lane-basal-r71-v5.jsonl python -B -m unittest discover -s "$P" -p 'test_*.py'
```
5/5 tests passed (actual archive, exact alias certificate, nonalias numerical improvement control, free vs blocked zero-budget, invalid/infeasible budget/coefficients). Final actual archive-only solve passed 14/14; an initial NumPy/Torch test harness type mismatch was corrected before this run, no candidate/native state had changed. `results.jsonl` is unmodified final 17-line stdout and `tests.log` is exact successful output. No full repo CI invoked for this report-only commit; no new native experiment or main changes.
