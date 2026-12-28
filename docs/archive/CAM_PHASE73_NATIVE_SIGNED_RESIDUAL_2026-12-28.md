# CAM LXXIII: tighter actual signed weighted residual certificate

**Experimental improvement to strict bounded native ternary transport, default off.** Refines the LXI worst-case residual bound using the actual encoded residual, without accumulating a full dense FP32 proposal inside the selection gate itself. The existing diagnostic ternary scope still separately builds native dense/used shadow proposals for independent verification, so this is not an end-to-end shadow removal, speed or total RAM claim.

For actual physical tick t, let x_t be native credit, q_t the actual decoded ternary credit, and R_t=Σ_{u≤t}(x_u−q_u). For each actual Mesh edge, the effective coefficient a_t includes the sampled physical eligibility, per-tick DA, native task modulation and denominator, plus NMDA gain for recurrent edges. The discrepancy for the frozen proposal equals

Σ_t a_t(x_t−q_t) = a_T R_T + Σ_{t=1}^{T−1}(a_t−a_{t+1})R_t.

Evaluate the signed telescoping sum in FP64 with conservative allowance for its own arithmetic and the native FP32 accumulation/division. Take min of the previous uniform residual bound and this actual signed bound; retain earlier nonlinear row-branch and normalized L1 certificate, cap 0.001. Compute the actual quantized FP32 candidate in the gate, not a second dense candidate. If any row cannot be certified, fall back to actual dense credit. Exact actual resident source/tick/chemical sample alignment required. No scope changes clock, physical source, eventless credit or native update ordering.

## Fresh 593/599/601

228 common old training ticks, 1,056 matched new learning ticks across 3 arms (243 actual native Mesh writes/624 credit ticks), 2,568 actual evaluation ticks. Independent offline per-edge audit reconstructs from actual FP32 eligibility, base W, target index, credit/decoded q, scalar coefficients and chemistry; actual signed residual, original worst-case bound, rounded dense/quantized W proposals and native actual selected output all verified.

| Actual quantity per arm | Unguarded feedback | Previous strict .001 | Signed strict .001 |
|---|---:|---:|---:|
| Native writes / quantized |81 / 81|81 / 63|81 / 81|
| Exact dense fallbacks |0|18|0|
| Actual dense payload bytes |106496|106496|106496|
| Selected transported payload bytes |6980|24188|6980|
| Separate tick/shape metadata bytes |2312|2312|2312|
| Certified rows /31104 |31104|30959|31104|
| Max actual raw difference |0.00015651744|0.00015651747|0.00015651744|
| Max frozen raw bound |0.00021544917|0.00021544919|0.00015651768|
| Max admitted normalized row L1 |0.0003248453|0.0002431124|0.0003248453|
| Actual row branch changes |0|0|0|
| Old/new/fresh conditional correct |24/19/24|24/19/24|24/19/24|
| Old/new/fresh eventful |58/41/53|58/41/53|58/41/53|
| Free old/new/fresh correct |1/1/1|1/1/1|1/1/1|

**18 additional same-source admitted writes** over the previous conservative bound (also 63 prior-admitted vs81 signed-admitted evaluated on the *same actual residual-arm sources*, independently verified), no fallback in these fixtures. Selected payload 24,188→6,980 bytes (**71.14% smaller than previous strict**; 93.45% smaller than dense, 15.26×). With all quantitative safeguards retained, max observed admitted normalized drift is higher than previous strict but remains below its .001 cap; no claim that admitting more compressed proposals improves drift or learning. Exact observed language counts coincide; no both-correct pairs or language-competence claim. Any future branch uncertainty or excessive bound still requires exact dense fallback.

Source SHA eeea76bc71224fa6f04d5313ebbde9d64eb059449d2b9188ee2b9ce902313b73; [raw gzip JSON](cam_phase73_native_signed_residual_2026-12-28.json.gz) SHA f020b1b00cacb93fe7d302a6d889f63ceac7a92b0fed651dd804748cb1f96e8f; [independent audit](cam_phase73_native_signed_residual_audit_2026-12-28.json) SHA b5b19c05112bb94d59b3c5ed62ffc7956d5d3c997e7f7135ea926b3871b19d69.

Research motivation: [error-feedback compression](https://proceedings.mlr.press/v97/karimireddy19a.html), [BrainTrace](https://www.nature.com/articles/s41467-026-68453-w), [event-driven eligibility propagation](https://arxiv.org/abs/2511.21674). The explicit native signed weighted certificate does not extrapolate an unweighted error-feedback theorem to changing nonlinear model dynamics.

## Regression gates

Focused 1 passed. CPU contract + CAM: 3,408 passed, 8 skipped, 15 subtests passed (395.93 seconds); NightLab/native generation: 1,007 passed (82.77 seconds). Separate selections, not additive.

G3_tested=false; release_permitted=false.
