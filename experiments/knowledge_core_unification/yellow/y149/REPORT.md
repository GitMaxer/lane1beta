# Y149 reproduced and localized full-owner digest divergence
Pinned original Y108 stock and Y136 STOP-quarter runner preintervention
code, independent seed3803 owners, exact first native 180-tick wave.
Initial runtime-tree full digest identical.  first-wave full digests
differ, but every actual observed training/source/score/capture row
field equal except start arm label and wave-anchor full owner digest;
projector, bank, sidecar and original acquired source ledger equal.
All exported top-level branches identical except core. Complete
deterministic typed subtree partition compares every value via same
native data_sha256 (no omission, no mutation). Exactly 18 differing
leaf paths, ALL core.language_memory_records[i].observed_at, i=0..17.
No other differing leaf/subtree digest, all actual RNG branches,
Mesh and language loop digest exact.

Actual creation at ziwago/organism/flat.py:4380:
observed_at uses wall-clock UTC datetime.now().isoformat().
Independent runs have different wall-clock observation times
despite identical measured neural trajectories. That is the
localized reproduced first-wave discrepancy, not an inference
from matched logits alone. Preserve real wall-clock provenance,
never omit it from full owner save/restore integrity.
Initial diagnostic failed explicit oversized leaf cap; bounded
partition retry completed both original independent runs, raw streams
retained, prior owner SHA itself not reproduced (different timestamp).
This does not retroactively prove all prior 1080-tick hidden states
identical. Next prospective diagnostic records separate full and
explicit timestamp-only comparison fingerprints; full digest remains
mandatory within every owner. No native default/main/shared.
