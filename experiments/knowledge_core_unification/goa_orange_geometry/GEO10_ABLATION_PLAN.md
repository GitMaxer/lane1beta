# GEO10 fixed-orientation curvature ablation (before full result inspection)

Companion diagnostic to the frozen GEO10 protocol, no change to main selection/threshold. For every 12-panel run, reconstruct exactly the CAL-selected curved model and FIT-trained Euclidean-full arm with their already CAL-selected learning rates. Require identical training state digests and FIT/CAL/HELD inventory digests before comparison. No HELD optimization or model choice.

1. On the curved arm's learned W,b and all the same supplied candidate lists, replace its curvature/product metric with plain Euclidean squared distance, no retraining and identical tangent cap. Difference isolates the effect of this scorer change at the learned affine orientation, not a population causal claim.
2. On the Euclidean-full arm's learned W,b, replace only its metric with the already selected curved mode, no adaptation. Same tangent cap and list. This separately tests whether geometry transfers without fitting its coordinates.
3. Score each positive pair in its recorded direction and reversed direction at the same fixed orientation for both matched scorers. Count forward wins, reverse wins, exact ties. This tests asymmetry of the scoring orientation (query-only b), not that the reversed pair is a verified false fact. No graph traversal or native/HKB intervention.

Report all panel deltas and replay receipts; no promotion from HELD ablations, no HKB/native default.
