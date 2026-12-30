# Y39: actual current-W population-mode perturbation
Source-only common population direction fitted on 18 actual earlier-context
ONSET training observations per owner, before any held results.
Use archived exact current W candidate columns at B (nine observed content
tokens + EOS), frozen actual source ONSET probes. No inference, physical
dynamics, W mutation, target-based gating or held feature reconstruction.
Independent later contexts (18 each) are source-disjoint for geometry fit.
Fresh 3719 added after original two archival Y31 owners. Fit did not use
source targets or scores. Baseline actual candidate margins match to 1e-10.

| Seed | Baseline positive margins /36 | Remove common | Matched uniform energy | Matched sham | Unit common residual | No population |
|---|---:|---:|---:|---:|---:|---:|
|3607|15|20|19|19|22|21|
|3613|20|20|19|19|21|19|
|3719 (fresh)|21|29|30|30|28|30|
|All|56|69|68|68|71|70|

Common removal discarded 87.2–96.6% block energy across source groups
(later-context residual energy .0610, .0345, .0450 of unit original).
All three source probes gained or tied in aggregate; no original
positive margin crossed below 0 under unnormalized common removal,
whereas matched uniform and sham each lost one at seed3613.
Unit common residual gives 71 vs56 total but not best on fresh3719.
Thus attenuation itself explains much of benefit, **not strong
direction-specific improvement**. A common-mode signal may favor EOS
or wrong content; it is not proven globally harmful in actual speech.
36×6×3=648 independent diagnostic score-mode rows, full candidate
margin recalculation and raw SHA for all three passed.
Next Y40: actual same-owner live read ablation, source qualification,
common residual vs matched energy, zeroed block and stock repeat.
No default change or full-vocabulary inference claim.
