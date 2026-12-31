# Y232 — correlated uncertainty exposes unsafe recurrent inference

**Detached candidate, statistical heuristic.** Three fresh seeds 10531/10559/10567 × 256/512D × isotropic/clustered pool × random or D-opt source acquisition, actual learned residual M at frozen U; 192 held panels, 9,216 paths from independent inputs, length 1–16 and repeated/noncommuting roles. All prediction vectors are original admitted `Memory.compose`; the new mechanism only attaches uncertainty and optionally refuses the inference. No answer or target in query. Three focused tests pass: repeated scalar parameter variance n² vs independent-hop n, actual finite-difference Jacobians and explicit Kronecker covariance, current source revocation and calibration overlap refusal. Independent noisy one-step calibration groups do not overlap fit or validation.

Stock admitted 5,164 / 9,216, of which 3,907 meet strict independent clean-target threshold relative squared error <1e-3 and **1,257 do not**. The unchanged original support gate refuses 4,052. Apply each predeclared score cutoff 1e-3 to the already admitted paths:

| Method | Correct retained | Wrong retained | Additional refusals | Wrong among accepted |
|---|---:|---:|---:|---:|
|Stock support|3,907|1,257|0|24.34%|
|Independent-hop variance|3,857|147|1,160|3.67%|
|Shared-role Jacobians|3,794|52|1,318|1.35%|
|Shared + independent one-step empirical scale|3,633|13|1,518|0.36%|

Shared+scaled removes 1,244/1,257 inaccurate admitted paths (98.97%) while retaining 3,633/3,907 correct (92.99%). It **does not repair** the underlying learned operator or guarantee future error rate. At equal accepted count 3,646 (descriptive held-score ranking, not a deployed threshold), shared unscaled / independent / shared scaled yield 9 / 50 / 13 wrong; calibration mainly increases conservatism, not better ranking. Within the 71 mixed-error world/path panels, mean AUC ~0.921 for all methods, so global separation partly reflects differences in acquisition conditioning. Use actual coverage/error tradeoff, not headline alone.

Repeated A at 8 hops: median shared/independent estimated variance ratio 5.91; in 12 model-internal Monte Carlo checks of the **same sampled operator reused** the median analytical shared trace / empirical trace is 0.9997, independent 0.1579. This validates the first-order model under its small perturbation assumptions, not actual external uncertainty coverage. AB at 8 has median ratio 3.43; signs/cancellations can lower or raise shared variance. At clustered+random, stock 153 correct/1,156 wrong vs calibrated 50/1 (very conservative); clustered+D-opt stock 1,278/29 vs calibrated 1,233/3. Acquisition diversity and honest uncertainty are complementary. [Raw panels and Monte Carlo](results.json), [derivation](PLAN.md). No native activation or factual promotion.
