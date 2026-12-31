# M285 — negative result on prior-novelty-normalized forecast calibration

Six fresh overlapping actor panels, same actual source model, calibration12 and held6 actor groups per panel, 36 held group cases. Novelty normalization based only on bounded prior distance to three nearest independent FIT actor groups, reference median per TUNE actor, scale clipped .5–2; calibration score maximum RMS error / prior scale, query-time radius rescaled. Same model, actual calibration receipts and held queries as unscaled control. No forecast target in scale. 12/12 stale refusal tests after calibration revocation.

| Method | requested | held coverage | mean RMS radius |
|---|---:|---:|---:|
| plain |80%|30/36|.329921|
| novelty |80%|30/36|.445927|
| plain |90%|36/36|.438039|
| novelty |90%|33/36|.594825|

Both refuse unsupported95% at12 calibration groups. Novelty scaling widens radius ~35–36%, with same or worse empirical coverage. **Reject as default**; simple distance is not calibrated prediction risk for this dataset. Source-aware uncertainty remains explicit and empirical, no assumption of actor exchangeability proved. [Split conformal under nonexchangeability](https://www.jmlr.org/papers/v25/23-1553.html), [KIT](https://doi.org/10.1089/big.2016.0028).
