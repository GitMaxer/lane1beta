# Y293 — antipodal even state does not reliably improve odd next-event prediction

Nonlinear max competition means the odd response alone need not be Markovian. Test the hypothesis that the actually observed even/common state at the same first target event (not future states) improves conditional prediction of the second odd event. All previously observed Y272 trajectories and Y280 seed21911 used as exploratory data. Each physical sign pair is still source-owned; no generated source observation. The equal-block normalized fit-only representation concatenates centered odd and even states; per-gain ridge with linear interpolation and the fixed previous anchor-validation lambda grid. Controls: odd only, even only, deterministic fit-only permuted even block, odd+reference, odd+input, direct input, mean drift and identity. No held-source selection. Independently solve the selected fits by primal SVD and dual ridge.

| Seed | Odd+even intermediate / held MSE | Odd-only intermediate / held MSE |
|---|---:|---:|
| 21701 | 4.289e−7 / 1.035e−6 | 1.454e−7 / 5.665e−7 |
| 21703 | 1.059e−6 / 4.019e−7 | 3.150e−7 / 3.340e−7 |
| 21707 | 4.664e−7 / 1.230e−7 | 4.608e−7 / 1.992e−7 |
| 21911 | 3.819e−7 / 3.258e−7 | 4.309e−7 / 2.314e−7 |

Independent primal/dual audit agrees on 368,640 full coordinates. **0/4 strict gates** against all controls on both gaincal and held. Even state may help particular cohorts but is not a robust general improvement, despite preserving the physical nonlinear observation. This is measured conditional next-event prediction with a genuine first event already available, not initial gain synthesis or fact retrieval, and no new ticks. No default activation.

Before data from fresh Y280 seeds 21913 and 21917, fix the exact same independent diagnostic, no feature/weight/ridge grid changes; no promotion unless both independent intermediate and held gates pass every control on each fresh seed. This uses already authorized Y280 observations, requires no additional native ticks. Keep the primary Y280/Y285 gates unchanged. Future targeted learning should distinguish physical zonal forcing from recurrence (Y292), rather than blindly concatenate more features. [Exploratory results](exploratory.json).
