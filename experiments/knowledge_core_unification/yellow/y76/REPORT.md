# Y76: reconstruct historical fixed-feature score trajectory
Native local original SGD W'=W+eta z e^T. For a genuinely observed
source ONSET q with actual score vector s at training position i,
diagnostic frozen-feature scores at a later phase:
  s_T = s_i + sum_{j>=i} eta_j (q_i · z_j) e_j.
Every actual error reconstructed from original 50,257-way score,
exact CE SHA, projected feature, original gain. All432 original
writer positions per Y64 owner checked consecutive exact W
before/after raw SHA; eventless positions have no W update.
FP64 accumulation omits individual native FP32 rounding and is
not an exact later W reconstruction without actual W capture.
Calibration on separate actual Y54 known seed3803 current full-W
snapshot: 36 source probes, 1,809,252 full-vocab score comparisons,
max delta2.071e-6, max margin delta2.865e-6, same winners36/36.
Use conservative .001 diagnostic margin band, not formal guarantee.

Final Y64 held incorrect 58 total (28 stock+30 zero):
- 32 last actual scored training ONSET still negative immediately
  after its own actual local update (14 stock,18 zero). Of these
  31 still negative on frozen feature at final,1 stock later positive.
  Thus substantial acquisition bottleneck even before forgetting.
- 17 own update positive but final frozen feature negative
  (8 stock,9 zero): projected rank-one interference over time.
- 9 own update and final frozen feature positive but held wrong
  (6 stock,3 zero); plus 1 previously negative later positive.
  Actual source-to-held representation differences matter here.
All 58 have observed historical features. 19 held-correct cases
have negative final historical frozen margin (9 stock,10 zero);
frozen features do not determine actual live speech. Never claim
the forecast is a physical generation. In phase4 new incorrect
stock10, zero10; six each own-after negative, so acquisition
constraints essential, not merely prevent later losses. Y75
high source-anchor recoverability motivates more useful native
local acquisition while preserving old full-vocab floors.
