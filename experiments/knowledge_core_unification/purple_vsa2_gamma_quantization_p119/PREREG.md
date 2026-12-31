# P119 — calibration-pinned role-specific gamma quantization

Existing Flat uses one slot/81 bins; existing composer uses 6 slots×20.
P118 tests detached physical delivery. P119 isolates actual 64D source
quantization at same 3 active slots, 20 bins/slot, 192 events per clause.
Test a role-specific persisted value scale learned only from independent
calibration, versus fixed native .5 and one globally calibrated scale.
Use separate instances of existing codec per role (no changes to runtime),
combine their raster conceptually, same event and timing budget. Scales
computed from the maximum component across calibration vectors, ×1.10,
clamped [.12,.5]. No held adaptive scale, no rescaling side channel.

Three fresh actual Flat seeds 10351/10353/10357. Independent calibration
name sets, verbs; held new names and verbs with length variation, actual
BPE vectors pooled within explicitly observed spans. Evaluate no corruption,
matched ±1-bin jitter and 10% matched event drops; fixed masks across arms.
Measure mean/max normalized reconstruction error, true source angle,
exact quantized collisions, nearest original anchor retrieval including
new unseen anchors (diagnostic oracle, not inferred factual knowledge),
clipped components, energy and timing budgets. No semantic readout claim.
Gate per-role scale vs both baselines: noiseless MSE lower than fixed
and global on every seed; no increase of wrong nearest anchor under jitter
or drop, clipping <1% held components, no new collisions. No runtime default.
