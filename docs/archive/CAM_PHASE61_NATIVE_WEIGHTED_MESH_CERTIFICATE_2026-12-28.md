# CAM LXI: weighted eligibility error certificate and real dense fallback
**Default-off physical Mesh transport. Strong bounded local certificate and actual fallback, not a global learning or throughput claim.**

LIII's first-order error feedback bounds the cumulative population-credit residual r_t=Σ_{j≤t}(x_j−q_j), with |r_t|≤S/2 for the actual ternary scale S. This does **not** by itself bound weights if eligibility or chemical gain varies. At the actual native Mesh learning call, for each frozen actual edge target, take a_t=(native learning rate × task modulation × tick dopamine gain × actual per-tick eligibility / native temporal denominator), additionally multiply by actual tick NMDA gain for recurrent edges only. Summation by parts gives

```
Σ_t a_t (x_t−q_t) = a_T r_T + Σ_{t<T} (a_t−a_(t+1)) r_t
|weighted error| ≤ (S/2) (|a_T| + Σ |a_t−a_(t+1)|)
```

Include conservative float32 operation-rounding and subnormal allowance, apply the exact native active-edge mask. Then use an explicit interval around the rounded quantized proposal to certify the same native row veto/open branch, and bound the clipped/renormalized row L1 difference by conservative sum/normalization rounding. If any row is uncertain or exceeds row-L1 cap, pass the **actual original dense credit** into the existing physical Mesh update, not merely label it fallback. Observe-only control retains feedback transport without guard. Independent audit reconstructs from complete offline actual base/target index/eligibility tensors and tick chemical samples, verifies direct weighted sum vs residual telescoping, all local FP32 proposals, source/used/after hashes and actual native Mesh update. Offline receipt arrays are not counted as compressed transport.

## Actual fresh-seed results

Seeds379/383/389: 354 matched physical training ticks per arm (1,062 across three), 79 actual native Mesh writes/204 credit ticks per arm (237 writes and612 credit ticks total), no added ticks. Compare existing feedback transport, tight or wide whole-dwell certificate (actual selected transport).

| Quantity | Feedback observe (.005 diagnostic) | Guard .001 | Guard .005 |
|---|---:|---:|---:|
|Actual quantized calls /79|79|74|79|
|Actual dense fallback calls|0|5|0|
|Actual dense reference payload B|104448|104448|104448|
|Actual selected transport B|6844|11624|6844|
|Separate tick/shape metadata B|2264|2264|2264|
|Certified rows /30336|30336|30294|30336|
|Uncertain native branch rows|0|0|0|
|Actual branch changes if quantized|0|0|0|
|Max actual frozen raw error|.000112490|.000112498|.000112490|
|Max frozen raw bound|.000159295|.000159296|.000159295|
|Max actual admitted normalized row L1 drift|.000294119|.000274226|.000294119|
|Sum frozen dense-vs-used Frobenius drift|.0151841|.0131426|.0151841|

Tight guard admits 74/79 actual writes (93.67%), dense fallback 5, still reduces the narrow selected payload by 88.87% (8.99× smaller), and reduces summed actual frozen proposal drift by 13.45% relative to unguarded feedback. Wide/observe selected payload 93.45% smaller (15.26×). A cap rejection is conservative, not evidence that the measured native branch actually changed: zero branch uncertainties/changing actual branches in this sample, 42 rows failed the tighter row cap bound. Report payload and separate metadata; no whole RSS/communication speed claim. Verification computes a dense shadow proposal in this experimental scope, not a production speed optimization. Later actual-residual-aware bounds may reduce conservative rejection/verification work.

All observed native evaluation counts exactly the same in three arms: old conditional37/72, new29/51, fresh35/66; free old/new/fresh4/3/3, no both-correct pairs. This demonstrates small-fixture matched downstream outcomes, not full exact weight equality to ordinary dense long-run training or language generalization. The certificate is frozen one-dwell actual coefficient bound only; eligibility, chemistry, and weights can subsequently evolve.

Source SHA 7280c4791f9772b7c7dd52f7eb4d1f03925888e9357c95c70bbd63af6b25587d; [raw gzip JSON](cam_phase61_native_weighted_mesh_certificate_2026-12-28.json.gz) SHA 03f43302780108727edccefa20078b552d37429a4fdc8ba4aa36366a2bf2cc8a; [independent audit](cam_phase61_native_weighted_mesh_certificate_audit_2026-12-28.json) SHA 40616abfa462473d042b823e80acd84ea98d91ce2ff595daba02a7271924a01a. Unit3 passed.

## Research
- [Karimireddy et al., Error Feedback Fixes SignSGD, ICML 2019](https://proceedings.mlr.press/v97/karimireddy19a.html) motivates error feedback, but its optimization result is not a per-edge native eligibility proof.
- [Event-driven eligibility propagation in large sparse networks, 2026](https://iopscience.iop.org/article/10.1088/2634-4386/ae96d1), [BrainTrace 2026](https://www.nature.com/articles/s41467-026-68453-w). The present explicit summation-by-parts certificate is distinct and tied to actual native Mesh coefficients.

G3_tested=false; release_permitted=false.

Local CPU contract: 3381 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
