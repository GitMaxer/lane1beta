# HDC94 — DC-preserving actual physiological context

Same 962 actual archived scored local observations, fixed ordinal window32, beyond small ring lag, two explicit no-training fixes: initialize steady state to first *observed* sample (not invented historical data); constrain analytic readout unit DC, or store first-sample anchor and use one fewer reservoir scalar. One independent affine covariance unit test passed (fixed offsets up to1000 for both Legendre and exponential, two orders, three lags). Exclude near-constant targets from centered comparisons only by preregistered relative variance threshold; retain raw JSON. At order16:

| Actual channel | Zero-init polynomial | Steady-init polynomial | Explicit anchor (15+1) | Steady-init permuted | Prefix mean |
|---|---:|---:|---:|---:|---:|
| NMDA mean | .750 | .058 | .060 | .864 |1.560|
| Feature norm |4.866|.707|.715|.864|1.160|
| Temporal rate norm |.669|.670|.677|.859|1.028|
| DA per reported tick |.857|.861|.865|.896|1.001|
| Mesh winners |.776|.773|.789|.882|.958|

Order8 NMDA 2.379→.123, permuted .927; feature 12.483→.827. Exact DC constrained readout temporal rate .662 and winners .764 at order16. The strong NMDA benefit is actual ordered archived aggregate reconstruction, not new physical time simulation or learned speech. Near-constant block norm panels (20 per block/order16 beyond ring) remain nonsignificant; remaining 304 windows per block show error .94–.98, no substitute for exact event history. Retain the narrow slow NMDA/context candidate; independent cohort and integration must use actual event/tick boundaries. No new source or inference authority.
