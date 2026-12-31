# Y35: forecast useful rehearsal rather than the weakest margin
Y31 risk-only native intervention negative. Reconstruct actual local SGD
rank-one ONSET and STOP vectors from each source's last actual native
training receipt, candidate columns and 50,257-way teacher error SHA.
Each candidate source j has a hypothetical additive score perturbation
at frozen source probe i: delta S_ij = sum over observed positions p of
gain_jp * (x_i dot z_jp) * error_jp. STOP uses its historical actually
projected feature. This is a linear frozen-coordinate approximation, not
promised native future gain/feature/error, not an external W fit.

Greedily choose 6 old sources per context, alternating context,
maximizing aggregate softplus margin loss decrease and penalizing erosion
of initially positive margins below their min(0.05,initial) floor (lambda=4
defined before observed Y35 result). Every hypothetical change is evaluated
on ALL old/new training source probes; no held labels or outputs enter
selection. Candidate source inventory is the Y31 verified current sources.
Historical, no native activation.

Across six actual Y31 archives, forecast vs realized frozen margin change:
Pearson r 0.95968–0.99496; margin MAE 0.0771–0.1662. Realized reconstructed
direct score changes from the actual 72 later native re-presentations,
not inferred from held answers. The reconstruction preserves the full
softmax error SHA; frozen-feature predictions are not actual future speech.

| Seed | Baseline positive /36 | Actual risk-only after | Hypothetical interference-aware |
|---|---:|---:|---:|
| 3607 |15|12 (lost 9)|16 (lost 3)|
| 3613 |20|12 (lost 11)|24 (lost 3)|

Hypothetical positive losses 6 vs 20 actually reconstructed in risk arm.
Next: prospective native fresh-seed arms with source proof, equal physical
ticks, identical initial owners, actual held output. No release permission.
