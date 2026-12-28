# Native basal nonnegative row-gain: feasibility before training

**Status: negative / limited local feasibility; do not activate.** A standalone
CPU experiment on `30bda21e216b1053e730d6742d43dbf687bda868`, runtime digest
`6dac19019ffd18de570809a18b61409f04dbf9e8f2e64d51bbcab8c42f206f99`. This is not
Frontier TDR/CA3, a bank trust-region, or a full-gradient SLL experiment.

## What was measured

`train_wave_with_neuromodulator_reward(..., training_modules=['dendritic'])`
really invoked `ReadoutRegulators.learn_token` → `apply_local_update`
(`ziwago/cognition/language/parts/regulators.py`, lines 52–71 and 289–355)
→ `FusiZenkeCascadeMetaplasticityShield.apply_sparse_update`
(`ziwago/cortex/next16_core.py`, lines 637–656). The observed update is only
the immediate `w_dend_out` basal matrix write, before later protected-core,
Fisher, sparse-bank, CA3 and other updates. It uses actual positive NMDA
plateau drives, full active-dendritic-vocabulary error, actual local MCA/ACL/DCC
row gains, actual step-limited scale, and **preceding** shield attenuation.
All runtime regulators remain enabled as stock. No new inference hook,
learning default, output mask, hidden filter, owner mutation, external model
or private checkpoint. All candidate replays call the actual local writer on
independent cloned basal matrices and shield state; none train the organism.

Fresh stock Flat 4×256, 8,192 dendritic rows, CPU Torch 2.16.0+cpu, one thread,
seed 71, public GPT-2 BPE source vocabulary 50,257. **Dendritic active output
columns are dynamic, not full BPE logits**: A green/yellow/EOS (3 columns),
each B trial adds orange or purple (4 columns) from the exact same A snapshot.
Four train-only A prompts (cloth/lantern × green/yellow), one stock A wave;
two separate prospective B content writes (bead orange, banner purple), each
run with its real EOS writer and independently restored to A. Exact fixture
strings and token IDs, source/runtime/asset hashes, observed native weights,
errors, gains, attenuation, row indices, per-anchor logits, physical frame
receipts, and restoration results are in the compressed raw receipts. No
heldout labels, anchors or fitting. A rank results are **fixed train-anchor
basal matrix** scores only, not whole free language acquisition.

## Mathematical problem / limits

On the actual nonzero B rows, let `d_B` and each `d_Aj` be fixed nonnegative
captured drives, `a` the native MCA/ACL/DCC row gain, `h` the actual *prior*
shield attenuation. Fixed weights `alpha_j=1/4` for four A content anchors;
EOS anchors separately reported but not optimized. An extra multiplier
`0≤g_i≤1` gives the mathematical rank-one direction

```
ΔW_i = actual_scale * d_Bi * actual_error * a_i * h_i * g_i
b_i = d_Bi² a_i h_i
c_i = (Σ_j alpha_j d_Aji) d_Bi a_i h_i
maximize Σ b_i g_i subject to Σ c_i g_i ≤ fraction * Σ c_i
```

This constrains the scalar projected aggregate overlap in the basal error
direction, **not** per-anchor score, margin, retention, actual total loss or
all native writes. Because inputs and `a,h` are nonnegative, positive benefit
at exactly zero budget requires at least one `b_i>0,c_i=0`. The optimizer
first admits such rows, then sorts positive-cost rows by `b_i/c_i` with a
stable row-index tie-break (exact rational comparison of represented FP64
coefficients), admits at most one fractional row. The comparator uses one
uniform global gain at the same aggregate budget. No adaptive hyperparameter
tuning on observed A failures, no claimed universal infeasibility.

The real FP32 update is evaluated by the **actual native sparse writer**, not
just an outer-product formula. `g=1` reproduces the immediate stock weights
and the shield byte-exactly for both observed B writers; `g=0` changes no
basal weight in this immediate writer (shield trace may still decay, later
writers are outside this model). Calculated cost and benefit are projected
from the rounded weight delta along the actual error, normalized by scale.
Exact strict floating budget compliance is not inferred from the analytic
constraint; finite precision residuals are separately measured. Native basal
scores use `ReadoutMath.sparse_logits` on fixed captured states with detached
telemetry and unchanged logit scale, across every actual active column.

## Result (seed 71, two actual prospective content writes)

| Aggregate budget fraction | B0 optimum / global retained stock benefit | B1 optimum / global |
|---:|---:|---:|
| 0% | 0% / 0% | 0% / 0% |
| 1% | 1.20% / 1% | 1.10% / 1% |
| 5% | 5.99% / 5% | 5.49% / 5% |
| 10% | 11.97% / 10% | 10.99% / 10% |
| 25% | 29.93% / 25% | 27.47% / 25% |
| 50% | 59.86% / 50% | 54.95% / 50% |
| 100% | 100% / 100% | 100% / 100% |

Both content writers use 32 active NMDA rows; **32/32 overlap positively
with the weighted A content panel** in each case, 0 exact free-benefit rows
in either. Native local gain around 0.00164, preceding attenuation 0.943–0.989,
actual scale ~14.115 (all current local regulators retained). Stock projected
benefit B0 0.00160698235, B1 0.00159953324; stock projected cost B0
0.00048098687, B1 0.00043943865. Max absolute analytic-vs-rounded coefficient
residual ≤4.81e-11; immediate weight residual ≤6.51e-10. Candidate replay
covered 28 gain arms (7 budgets × two methods × two real writers).

**Aggregate budget can hide per-anchor damage.** At the 10% cost budget,
B0 optimal fixed basal rank improves 2→1 while global stays 2, but optimal
worsens 1/4 A content anchor ranks (A1); uniform global preserves all 4.
Max absolute old content logit drift is 0.024822 optimal versus 0.020733
global. At 25% B1 both worsen 1/4 A ranks; optimum max drift 0.057099 versus
0.051959 global. The complete per-anchor raw logit drift matrix and before/
after ranks and margins are in `receipts.tar.gz`, not averaged away.

No go for expensive B training or activation on these two examples. There
is some analytic advantage over global attenuation but it is small and can
concentrate harm in an individual anchor. A future study could preregister
separate per-anchor bounds (multi-constraint LP or minimax) and heldout
retention tests; this branch deliberately does not implement that follow-up.
No claim of whole native matrix/core/Fisher/bank or free language benefit.

## Strict controls and negative instrumentation history

The first probes refused to report B results because raw full-owner stock
hashes after repeated restoration differ in process-local cache version
counters. Exact recursive comparison identified **only** the version field
(`items.5`) of five native `_apical_episode_cache.memory_stamp` entries
(`flat.py:2851`, documented `id`, pointer, shape, dtype, tensor `_version`).
The experiment controls this explicitly using two stock attempts with no
writer instrumentation followed by observed stock from exactly restored A.
It requires all semantic report fields exact (only elapsed and throughput
are excluded), no snapshot field differences beyond those exact version
counters, and identical per-path version increments in the unobserved-repeat
and observed-repeat comparisons. It preserves raw distinct owner hashes
and actual differences rather than claiming bit-identical whole-owner
post-state across arms. Candidate analysis must preserve the observed
post-stock whole-owner hash **exactly**, and A/initial rollback hashes must
exactly match, including RNG. This qualifies the local feasibility evidence,
not full replay parity. Failed attempts archived alongside final receipt.

## Reproduction

Public BPE files must be externally provided under `<assets>/data/gpt2/`:
`vocab.json` SHA-256 `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783`,
`merges.txt` SHA-256 `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5`.
The script refuses a different pinned runtime or a dirty tracked checkout,
refuses an existing receipt path, and uses no saved checkpoints. Run on one
CPU thread; on the user's Windows machine respect AGENTS `tools/limited_run.py`
resource limits; do not run in parallel with heavy training/tests.

```bash
python -m pytest -q tests/test_basal_row_gain_feasibility.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python tools/probes/native_basal_row_gain_probe.py \
  --assets /path/to/public-bpe-fixture --output /tmp/basal-seed71.jsonl \
  --seed 71 --max-seconds 240
```

No GPU run, no private or real master checkpoint, no generalization test,
no end-to-end candidate inference; this is a limited analytic feasibility gate.

Final v5 physical proof (86.71 s): A 8/8 actual native content/EOS basal
writes on 40 actual integrated ticks, 4/4 unique fixed basal content rank1.
B0 and B1 each 2/2 content/EOS writes on 10/10 actual integrated ticks;
three native stock passes per B (two without writer instrumentation, one
observed) have exact physical-frame SHA on all 60 observed B tick frames,
exact semantic reports and the explicitly isolated cache version-stamp
increments. Final v5 numerics match v4. Stock A free generation was
attempted independently on all four train prompts using the actual default
native path, after restoring A. It returned **0/4 responses** (all refused,
not incorrect output): `RuntimeError: The mesh decoder has no learned vocabulary; train the new architecture first.` Dendritic-only training did
not teach SLL; fixed basal rank does not constitute native free acquisition.
All A free evaluations and candidate analysis leave the raw runtime hash
unchanged. Exact initial rollback including RNG verified. `summary.json`
contains the selected per-anchor and aggregate numeric results and raw
receipt archive SHA-256. `receipts.tar.gz` includes v1/v2/v3 refusals and v4/v5
qualified receipts, plus the exact v4 probe source.

Tests: **121/121 passed** (20 new solver tests + 101 neighboring native
MCA/ACL/DCC/Fisher/readout regressions) in 4.82 s with one CPU thread. Initial
collection lacked sparse-checkout `training/` compatibility module; fetching
that active module resolved it, no application code edit. Full repository CI
and GPU not verified in this experiment.
