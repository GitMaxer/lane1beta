# M264 — same source packet budget: group versus observation weighting

6 fresh overlapping participant panels,37 FIT/13 CAL/13 HELD groups; intentionally imbalanced real observation coverage: first12 randomized FIT actors up to8 recorded windows, others one window, no target-aware sampling. 962 actual source receipts, 2424 held windows. Both arms use identical active HKB packet values, identical total FIT weight37, same ridge/rank options and actor-balanced CAL/HELD metric. The difference is only FIT geometry weighting (equal source group vs equal observed row).

| Weight | Mean actor-balanced MSE | Mean per window MSE | harmed held windows |
|---|---:|---:|---:|
| Prior |.180783|.159991|0|
| Equal group |.075452|.067765|279|
| Equal recorded row |.068200|.060763|254|

Row-weighted geometry **9.6% lower actor-balanced error in6/6**, same actual source observations. The repeated observation should NOT count as independent evidence of factual truth, but its additional measured variation can improve numerical geometry even at fixed actor-wise validation. Separate inference weights from epistemic actor votes. Controlled observations imbalanced by actor coverage, not misinformation or adversarial duplication; do not infer general superiority of row weighting under malicious or dependent sources. M266 CAL-only interpolation tests independent panels. [KIT](https://doi.org/10.1089/big.2016.0028).
