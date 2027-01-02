# G53 — query-local trainable role-read order (not a learned fact)

Source: Fagin, Lotem & Naor, Optimal Aggregation Algorithms for Middleware
(JCSS 2003), https://arxiv.org/abs/cs/0204046: partial-score lower/upper
bounds and separately costed access. GOA here has explicit unsorted HKB
packets, not the paper's sorted-access model; no instance-optimal claim.
The geometric source itself remains unchanged; only reading order can learn.

For 3 device blocks, all query blocks and candidate base observed.
Fit a tiny grouped ridge predictor of each suffix's normalized distance
using only those currently observable quantities (base facet differences,
query per-role norm and max simplex distance; no candidate suffix values).
Prediction may only prioritize which missing block to actually read. It
never changes an interval, rank, verified source or stopping rule.
Compare G51 widest-bound, fixed role order, FIT-only mean normalized role
distance, and ridge with penalties .01/.1/1/10. Select on actor-disjoint
CAL actual read count, require >2% fewer actual calls than strongest
non-ridge control AND both CAL actors improve. Freeze per split before
HELD (whole omitted activity excluded FIT/CAL; HELD as prior G51).
Report held calls, exact geometric winners, model bytes and CPU overhead.
No default if gate fails. The alternative model is only advisory simulated
source scheduling at this stage, no actual HKB/source claim.

Also calculate a clairvoyant lower bound on packet count for this exact
certification class: all query/base reads plus every suffix of full
winner, then for every rival minimum number of its largest remaining
nonnegative actual contributions needed to push its partial lower distance
strictly above winner full distance. This is oracle-only, not an available
policy; measures possible room for improvement under the stated condition.
Same fixed split/mask-independent candidate sets as G51, 8 repeated actor
folds, no statistical independence across folds. No ECG used.
