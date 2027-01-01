# P78 — owner-local timing nuisance geometry: cross-owner portability rejected

**Decision: rank-2 timing nuisance model fails both cross-owner directions (0/4 CAL groups and 0/4 HELD groups; no release).** Owner-local geometry captures much of timing contrast and preserves a large but not complete fraction of order contrast on these source families. It does not define a universal owner-independent direction to subtract from the active physical read.

Uses the complete sealed P61 and P72 native experiment packets only: seed3669 and seed6101, distinct initialized owners, same six content groups, both source-only with exhaustive source receipt and exact restored stock baselines. No additional physical ticks or native code changes. FIT group0/1 independent from CAL2/3 and HELD4/5. For each of two directions, 8 actual normalized timing contrasts generate one rank-2 SVD basis, same-rank random and source-deranged shams; all FIT ranks valid. CAL/HELD are disjoint content groups from FIT and cross-owner, but CAL and HELD share the other owner; only two initializations exist. Both cross-owner directions use the same pairs and are not independent third-owner validation.

All 112 evaluated physical contrast entries valid (56 cross-owner and 56 same-owner descriptive): 64 timing entries and 48 order-swap entries, both actual committed events, nonzero measured read contrast, no imputation. These are contrast entries, not 112 distinct source families or new runs. First actual native full-vocabulary score receipts distinguish 112/112 entries; actual unprojected first winner differs in two timing comparisons per same/cross evaluation of seed3669 (group3), none of the evaluated fixed-slot order swaps. No projected scores are evaluated; actual W is unchanged.

## Cross-owner evaluation: mean fractions of normalized timing contrast energy captured

| FIT → evaluation | Group | Timing | Rank2 random | Rank2 source-deranged | Mean order residual | Min order residual |
|---|---|---:|---:|---:|---:|---:|
|3669→6101|CAL2|.0282|.0035|.0030|.9912|.9819|
|3669→6101|CAL3|.0276|.0026|.0041|.9895|.9722|
|3669→6101|HELD4|.0304|.0037|.0025|.9968|.9941|
|3669→6101|HELD5|.0270|.0011|.0074|.9943|.9896|
|6101→3669|CAL2|.0042|.0037|.0172|.9909|.9833|
|6101→3669|CAL3|.0074|.0039|.0128|.9972|.9940|
|6101→3669|HELD4|.0038|.0045|.0088|.9941|.9864|
|6101→3669|HELD5|.0077|.0058|.0104|.9986|.9960|

Each group fails the fixed capture ≥.30 and +.10 over both shams criterion. Cross-owner capture is 0.38–3.04%; the reciprocal direction underperforms the source-deranged sham in every group. Order residual >.97 is unsurprising when a basis captures so little signal of either kind (0/24 cross-owner order contrasts residual below .85 or .60).

## Same-owner descriptive context (held source groups, same fitted initialization)

| Owner | Group | Timing | Random | Source-deranged | Mean order residual | Min order residual |
|---|---|---:|---:|---:|---:|---:|---:|
|3669|CAL2|.6642|.0030|.4816|.9116|.8483|
|3669|CAL3|.6575|.0022|.4833|.9959|.9957|
|3669|HELD4|.6145|.0029|.4788|.9694|.9499|
|3669|HELD5|.6665|.0025|.4694|.9313|.7987|
|6101|CAL2|.6040|.0018|.0619|.9579|.8945|
|6101|CAL3|.6363|.0024|.0546|.9939|.9899|
|6101|HELD4|.6614|.0037|.0464|.9245|.8043|
|6101|HELD5|.5433|.0031|.0721|.8868|.7967|

Owner-local timing capture 54.33–66.65%, 8/8 descriptive groups meet mathematical thresholds, but 4/24 same-owner order contrasts lose >15% energy, 0/24 lose >40%. Source-deranged control captures ~47–48% in seed3669 vs ~5–7% in seed6101; nuisance estimate thus interacts with owner-specific source geometry even without semantic labels. Neither local fit can support a universal mapping. In-owner status is descriptive, not a promotion qualification; no test proves the removed component is actually nuisance rather than functional memory. Normalizing contrast rows removes amplitude weighting, so reported energy fractions are for relative contrast directions only.

## Next engineering decision

Do not subtract a global timing subspace from active 516D readout, W or source input; do not fit per-owner correction in production based on these results. A future native train-time hypothesis must independently acquire old/new lexical and role answers, hold out owners and content, confirm unsupported/termination behavior, and explicitly separate lawful relative chronology from a redundant latency cause. The evidence supports an owner-conditioned diagnostic and mechanism localization, not a correction. The actual chronological clock remains a meaningful source of physical distinction (P61/P72), and timing changes can be functionally important. Basis transport/alignment would be another preregistered experiment; it was not attempted or tuned after this failure.

Five independent component tests passed. Re-execution from the sealed P61/P72 packets reproduced the complete JSON byte-for-byte, including all 112 contrast receipts and per-control statistics; verify packet manifests before re-run.
