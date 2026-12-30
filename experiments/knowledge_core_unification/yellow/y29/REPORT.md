# Y29 — source-local interference risk from actual native credit

## Main finding

The strongest retrospective predictor of residual Q8 expression errors
is not recency or the margin at last learning, but **the margin of the
last actually observed training ONSET feature under subsequent actual
native local projector updates**. This suggests targeted source-qualified
replay should prioritize native readout competition rather than simply
more recent or more often seen memories.

This is detached analysis of previously audited actual Y24 training
receipts, not a new native replay trial or held-trained model. Two unique
seeds; two geometry arms per seed. Held answers only score the retrospective
prediction; none are used to construct the risk. The source bank records
only actual training-source observations.

## Mathematical analysis

For actual last observed ONSET feature $p_i\in\mathbb R^{516}$ and
target $y_i$, native rank-one write at later step $t$:
$$
 W_{t+1}=W_t+\eta_t z_t e_t^T,\qquad
 e_t=\operatorname{onehot}(y_t)-\operatorname{softmax}(W_t^T x_t).
$$
Thus frozen feature's candidate score change is
$\Delta s_i=\eta_t(p_i^Tz_t)e_t$.
Every actual observed later ONSET or STOP update contributes; when a
source is seen and scored again, replace its old frozen feature and
score snapshot with its latest actual training observation. Candidate
set comprises only the actual acquired content target IDs and EOS.
The reconstructed frozen margin
$m_i=s_{i,y_i}-\max_{r\ne y_i}s_{i,r}$
ranks risk, smaller margin = more risk. No held feature, held target,
or external fit enters the calculation. Approximation assumes rank-one
update and fixed past feature; no claim exact final native weights or
physical read features. Actual error vectors independently reconstructed
from the full archived vocabulary via native FP32 softmax and checked
against every stored SHA; actual applied update norm verified
(max absolute error 6.22e-8). 1,407 actual update records, 70,711,599
full-vocabulary score scalars. All four source raw SHAs match independent
Y24 audits.

| Arm/seed | Wrong final held | Risk AUC | Last observed margin AUC | Recency AUC | Wrong among top 12 risk |
|---|---:|---:|---:|---:|---:|
| Q8 3319 | 28/72 | .9205 | .5909 | .4537 | 11 |
| Q8 3343 | 30/72 | .9175 | .6460 | .3286 | 11 |
| reuse4 3319 | 45/72 | .8905 | .6263 | .5148 | 12 |
| reuse4 3343 | 48/72 | .9106 | .7109 | .4787 | 12 |

Q8 top-risk 22/24 wrong (91.7%), baseline prevalence 58/144 (40.3%).
Among the 54 earlier-context facts per owner, risk still AUC .9103/.8872
and top 12 includes 11 wrong in each. Diagnostic only: this does not prove
that replay will repair these errors. Since these results informed
selection, require prospective new seeds and training-only frozen rule.

## Proposed native read-only risk bank

`FrozenMarginBank` uses each actual training ONSET feature and its
native pair/credit receipt; retains only the latest scored frozen
feature per source, never held. 72×516×4=148,608 bytes of feature
payload (plus bounded metadata). At future live owner, compute directly
against current actual W's observed candidate columns instead of
accumulating approximate archived deltas. A deterministic FP64 frozen
projection is a risk estimate and not an inference output. Requires
current source authority supplied by the actual owner caller; no direct
native mutation, no new learned parameter, no target leakage.

Optional risk-weighted native contiguous seed windows:
$$
  p_i'=(1-\lambda)p_i+\lambda
  \frac{p_i\,\bar R_i}{\sum_j p_j\bar R_j},
  \quad R_i=\log(1+e^{-m_i}),\quad \lambda=.5.
$$
Only actual current source-qualified candidates contribute to a window's
mean risk; missing/stale sources do not become permission. Zero risk mass
falls back to original native sampling. Preserve native selection
support and actual trajectory window/callback budget. Equal-dose
randomized risk permutation and native priority controls required.
This is isolated read-only candidate code; no native hook or selection
activated. Four focused contract tests and independent rank audit pass.

## Next experiment

1. First qualify the actual native source-safe SWR write and natural
   recovery (Y28); ensure trusted evaluation-restored episode identity is
   reissued only across exact native acquisition boundary.
2. Extend exact payload provenance to **repeated acquisition events**:
   one actual pair identity and captured trace event per presentation,
   not one capture per source; source currentness separately checks
   first stored row and active fact witnesses. No target-derived join.
3. On fresh Q8 owners train to multiple contexts; capture actual
   training-only ONSET read features and evaluate margins against real
   current W. Compare predictive accuracy prospectively, then use
   native physiological SWR/rehearsal at matched actual physical and
   replay dose. Keep held targets scoring only, report old/new retention
   and complete content+learned EOS. Native trajectory selection must
   not be fabricated; actual source gate current at every callback.
4. Distinguish source readiness and native SLL credit. Native apical
   replay writes a separate SWR bank; if actual free SLL output remains
   insensitive, measure channel path rather than increasing replay
   dose blindly. Test local source-qualified cortical replay credit
   only after observing actual native event.

## Literature

Aljundi et al., *Online Continual Learning with Maximal Interfered
Retrieval* (NeurIPS 2019),
https://proceedings.neurips.cc/paper_files/paper/2019/hash/15825aee15eb335cc13f9b559f166ee8-Abstract.html
predicts future loss increases to select samples. Here observed native
local updates and stored training features supply a compatible
non-backpropagated risk diagnostic. Schapiro et al. (2018),
https://www.nature.com/articles/s41467-018-06213-1, human awake-rest
replay prioritizes weaker memories; does not establish our SWR scheduler.
Y24 source evidence and all native implementations remain unchanged.
