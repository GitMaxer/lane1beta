# V629 research rationale and next falsifiable test

## Primary sources and scope

- [IUPAC periodic table, 4 May 2022](https://iupac.org/what-we-do/periodic-table-of-elements/), [2022 official PDF](https://iupac.org/wp-content/uploads/2022/07/IUPAC_Periodic_Table-04May22_CRA.pdf), [IUPAC older table with machine-readable element/number mapping](https://list.iupac.org/reports/periodic_table/IUPAC_Periodic_Table-1May13.pdf). Fresh B labels are 14 Si, 22 Ti, 24 Cr, 25 Mn, 27 Co, 34 Se (canonical prompts only are taught). The source is not an inference-time database.
- Farajtabar et al., **Orthogonal Gradient Descent for Continual Learning**, AISTATS 2020, [PMLR 108, 3762–3773](https://proceedings.mlr.press/v108/farajtabar20a.html). Conceptual comparator for exact old-output protection. The Lane1 probe is not a reproduction of their neural benchmarks.
- Lopez-Paz and Ranzato, **Gradient Episodic Memory for Continual Learning**, NeurIPS 2017, [publication](https://proceedings.neurips.cc/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html). Conceptual comparator for preserving old behavior with constraints while admitting positive transfer instead of fixing all outputs. It does not establish biological local-learning equivalence.

## Mathematical policy

For a fixed post-storage runtime owner and canonical source inputs $q_i$, each independent
candidate dose $d\in\{0,3,6,12\}$ is applied from the exact same owner. The observed value
$e_i(d)\in\{0,1\}$ is the true native first decoder event flag, bound to actual physical
frame clocks by strict receipts. The policy returns the first dose for which
$\sum_i e_i(d)=6$, or refuses if none is admitted. No answer, score, or heldout result is
provided to the selector. Each probe rolls the owner back. The actual chosen dose is
then applied once to the training copy, and its cost is recorded separately from all
discarded admission scouts. The check is necessary evidence of physical availability,
not sufficient evidence of semantic competence.

With old physical trace matrix $X\in\mathbb{R}^{m\times516}$, exact fixed-score
protection for $\Delta W$ requires $X\Delta W=0$. The orthogonal projector sends a
candidate update feature $z$ into $P_Xz=(I-UU^T)z$, with columns of $U$ spanning
the old row-space. The native receipt exposes $\|P_Xz\|^2/\|z\|^2$, the actual remaining
directional support. The physiological recovery also changes the training trajectory,
so a rank/support difference is a measured correlate and mechanism candidate, not an
isolated causal estimate of the projector effect.

## Proposed V630, not implemented in V629

From the exact same admitted recovery state and same full physical source trace set,
compare the existing exact-score projector against a **bounded margin-feasible**
direction. Preserve per-row observed non-regression floors for target-vs-EOS and
target-vs-strongest-content competitor (STOP reverses the role comparison).
For each relevant pair $y,c$, require
$x^T(\Delta w_y-\Delta w_c)\ge m_{floor}-m_{current}$, with candidate
updates bounded by the same source radius and actual physical credit. This is
a slack constraint, not a requirement to freeze every noncompetitive logit.
A coupled target/rival update may be necessary when independent sequential writes
are blocked. Audit over the *full* 50,257-token vocabulary after rounded writes;
fail closed on any floor/radius or provenance breach. Use train-only floors,
real events, equal visit budgets, exact owner restore and heldout evaluation
only after the decision. Include the exact-score and preexisting dynamic-margin
controls. Do not select by heldout A or B and do not claim a positive result in advance.

No main/default changes, no fake spikes, no answer routing, no forced EOS,
no claim of hardware energy, full G3 or general refusal capability.

## Supplemental seed rule

Initial requested seed sequence was fixed to 6273 (prior stress control), 6291
and 6293 (fresh source inventory). Seed 6293 stopped before B storage because
A was 11/12 instead of the required 12/12. The next numerical seed 6295 was
announced to the user before observing its outcomes; it is a single supplemental
run, not a replacement or a hidden exclusion of 6293. No change to admission,
training, reserve inventory or A qualification threshold.
