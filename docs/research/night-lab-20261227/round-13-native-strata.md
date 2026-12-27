# Round 13 — native response twin and selective trust region

Base `24a8da7dc5c1f48e0d96cada9fd6a4a10f3091ee`. CPU PyTorch 2.6.0+cpu. Offline diagnostic only; no source physics, default routing, training, checkpoint, main or GPU changes. Rating E5/I4/C2/R0 = 16.

## Hypothesis and experiment

There may be a useful finite-response approximation locally, but a globally fitted derivative need not survive discrete route, raster or Mesh source changes. The test reuses Round05's genuine tiny Flat fixture with 3×128 controlled columns, 64 input dimensions, 32-token artificial vocabulary, seed19, C_m=2, FF strength .05 and six physical ticks per token. This is not a trained natural-language model. Unlike Round05's controlled routing experiment, no route lock is supplied. The actual native inference window makes its own routing choice (including its usual internal inferred dwell lock).

The genuine native free path supplies a prepared answer anchor and independent read-only observer parity control. Its actual first ordered vocabulary selects two distinct non-EOS content IDs 0 and 11. The training prefix [0] and reserved off-policy diagnostic prefix [11] are committed via the native FO and SON calls; no gold target is substituted into inference, no claim of useful generated text. After each prefix, the exact runtime state and prefixed physical history are pinned separately. A same-prefix perturbation changes only the nominated weights before a single actual next-token read. Every trial restores both the exact prefix anchor inside the evaluation transaction and the original organism outside it, with full SHA checks, never checkpoint reload masking state changes. Read and logits are actual native outputs, and the independent source ledger validates physical paths.

Round05's existing-contact row redistributions are expressed as independent axes (zone0, zone1, zone2, contact pair0/1) plus a reserved orthogonal pair2/3 (zone0). All materialized changes preserve existing positive support, original target IDs and every row sum exactly; no off-manifold scaling. Signs and held-out combinations are fixed before terminal measurements. Round12's observation discipline is reused: each real physical tick includes exact active IDs, explicitly unobserved zones and SHA of the actual post-reset physical v_d/v_a/v_s for active cells. These are not full pre-reset voltage recordings or surrogates.

## An ex-ante gate, not retrospective filtering

Calibration uses the two signed radii H=1/32 and H/2=1/64 on each of three axes, train prefix only. The centered finite slope is [F(+H/2)-F(-H/2)]/H. For readout, actual logits, and flattened full-window Mesh activity, an empirical odd-slope disagreement and even displacement are compared to a predeclared .15 tolerance and 1e-6 absolute response floor. These are finite differences, not backpropagated native derivatives.

A stratum requires identical physical tick IDs, ordered active zones, full native spike raster, raw and final Mesh source arrays, and native event availability. Train axes must remain in this stratum at *all four* calibration arms and pass both radius/nonlinearity checks. Before observing any reserved output, the gate requires the reserved prefix's zero-intervention baseline to exactly match the calibration stratum, the direction to be in the stable calibrated span, and L1 coefficient radius <= H/2. Unidentified direction, unmatched baseline, unstable axis or outside radius all abstain. A separate unconditional linear diagnostic is reported even when the gate abstains; it is not an admitted prediction. The retrospective same/switch labels describe what actually happened and are never used to fit or accept directions.

### Important findings

Even small signed active-zone Mesh redistribution can switch final source ownership without changing the raw winner, actual spike raster or cortical active-route schedule. Zone0 switched at all four calibration radii (one destination each); zone1 at three of four (one destination each). Dormant zone2 stayed stable but produced zero native read/logit/activity response. This is an observed sampled direction, not universally dormant anatomy. The unchanged raw proposal versus changed final source points to the recurrent competition boundary, not a zone-gating bug.

### Measured coverage and residuals

37 same-prefix actual native trials, **222 physical ticks** (not counting separate free-reference and prefix-anchor preparation). All trial transactions restored both anchors exactly. Every trial captures each physical tick with source and voltage receipts, including periods without events.

| Reserved control | Count |
|---|---:|
| Total rows | 18 |
| Identified-span rows (including dormant radius controls) | 16 |
| Unknown contact pair | 2 |
| Ex-ante admitted | 1/18 |
| Ex-ante abstained | 17/18 |
| Admitted nonzero-response predictions | 0 |
| Unseen-prefix admitted | 0/9 |

The sole admitted prediction was a new smaller-radius dormant zone2 null response: actual and predicted delta both exactly zero, relative error undefined (not perfect language prediction). Abstentions: 9 unmatched held-out baseline strata, 5 unstable calibration axes, 2 outside L1 radius, 1 unidentified direction. Across 16 identified-direction rows, 8 retrospectively preserve stratum and 8 switch final source. Two of the preserving rows are zero controls with undefined relative errors. The unconditional linear prediction's summed score-L2 errors are .003259863 versus .020352244 for the zero-change predictor (~84% lower summed absolute error). Their grouped residuals:

| Group | count | linear sum L2 error | zero sum L2 error |
|---|---:|---:|---:|
| retrospectively preserving | 8 | .000221710 | .001797583 |
| retrospectively switched | 8 | .003038153 | .018554661 |

These are sparse, correlated tiny-fixture observations, not statistically independent confidence intervals. The stricter gate admitted none of the nontrivial changes; reporting the unconditional error reduction as dependable calibration or successful training would be misleading. The reserved direction's actual score response .00013794/.00012868 at two prefixes is nonzero and unidentified, explicit failure of span coverage (its missing slope is not a real zero response).

Cross-prefix baseline ordered route differs at 5/6 ticks and final source at 2 destinations, native raster equals and raw winner equals. Every measured Mesh intervention changes zero route order ticks and zero spike cell entries, yet some final-source ownership changes reach 5 destinations. This distinguishes the recurrent source competition nonlinearity from an observed upstream spike-switch effect. The independent bounded FF slow-weight stress (absolute dyadic pair shift ±1/128 and ±1/256; larger tried controls rejected by exact row-mass guard) preserves all FP32/FP64 row totals and positive support. All four stress arms preserve the full stratum, with score displacement only 1.33e−7 to 1.84e−7, below the declared floor; no observed causal route/spike switch in this fixture. Negative results are not extrapolated to G3 or larger perturbations.

The reserved prefix follows a naturally different ordered routing trajectory. No guarantee that the same local linear approximation transfers across an unseen prefix even on the same living seed. A counterfactual model that always outputs a slope can appear better than the zero-change predictor but still be uncertified. This experiment separates accuracy from coverage and exposes abstentions instead of treating them as successful predictions.

[Actual per-arm evidence](round-13-native-strata-evidence.json) contains the original and restored SHA, prefix anchor SHA, intervention hashes, actual physical clocks and active-zone voltage hashes, source stratum digests, predicted/actual error and switch counts. A separate FF slow-weight stress arm moves equal dyadic mass between 32 existing positive contact pairs in each row (all three columns), checks both represented FP32 and FP64 row sums exactly, and measures the native next-token response. It is not fitted into the Mesh linear predictor or treated as a legal training transfer certificate.

## Reproduction and limits

```sh
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round13_native_strata.py
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_13_native_strata.py tests/test_nightlab_round05_response.py tests/test_wave36_response_secants.py
```

**24 targeted tests passed**, including 3 new tests, one unrelated pytest deprecation warning, 63.93 s.

This tiny fixture cannot establish G3 behavior, integration compatibility, language learning, a throughput improvement, or future free-generation success. For later outside training, propose a locally conditioned, uncertainty-bearing response twin: calibrated same-anchor and same-stratum slopes with explicit unseen-direction abstention; independently validated boundary models for raw→final Mesh competition and raster/route changes; measured multi-radius odd/even residuals; separate held-out future prefix families and direct native verification. Never turn an empirical finite secant into a global Jacobian or quietly accept unverified transfer through a gate that fails coverage.
