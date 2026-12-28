# CAM LVII: native bounded local CE margin step
**Experimental default-off, promising actual conditional result; free generation remains weak.**

Keep the native physical fork and its exact observed CE direction e=onehot(y)−softmax(xW). For the rank-one native projector update W'=W+αxe^T, the current observation's logit change in real arithmetic is α‖x‖²e. Compute the minimal nonnegative gain to meet all current target-vs-competitor margin inequalities with target gap 0.25, capped at min(2α_native, 0.25/(‖x‖²max|e|)). Compare against the actual ordinary native gain and normalized cap alone, not an external optimizer or a claim of biological equivalence. After the pilot detected the FP32 rounding boundary, add a bounded exact rounded candidate check: first 0.999 shrink, then halving, zero fallback; require max own-logit change ≤0.250001 and the actual same-feature CE does not rise by more than 1e-6. Use the existing native local weight update with selected gain, verify exact actual rounded W. No change to other physical channels, no extra dwell, no forward injection, no historical or evaluation labels in the decision.

## Native results

Fresh seeds307/311/313, 334 matched physical training ticks per arm (1,002 across arms), actual native preparation and per-position exposure schedules identical. Native feature/event availability can differ because synaptic updates alter later dynamics; distinguish scored actual events and actual nonzero writes. Independent audit reconstructs from full actual physical credit receipts, each W, logits, error, chosen gain and FP32 update.

| Quantity | Ordinary native | Normalized cap | Margin cap |
|---|---:|---:|---:|
|Actual scored local events|92|91|89|
|Actual nonzero native W writes|92|91|56|
|Sum of selected gains|18.9410|7.4455|3.7306|
|Max own-logit drift|.823621|.250000954|.250000715|
|Rounded backtracks|0|2|0|
|Post-update target gap ≥.249999|50|32|38|
|Old conditional correct /72|23|23|32|
|New conditional correct /51|17|17|20|
|Fresh conditional correct /66|22|23|28|
|Old/new/fresh free correct|0/0/0|0/0/0|4/1/2|

The margin arm reduces actual nonzero writes by 39.13% vs native and total applied gains by 80.30%, with stronger conditional counts (old 23→32, new 17→20, fresh 22→28) and seven individual extra free-correct cases (24/18/24 possible). Native vs margin evaluation eventful old/new/fresh 59/41/54 exactly matched; normalized 71/50/65. No both-correct pair in any arm. Native aggregate immediate training CE drop 55.527, normalized 20.384, margin 13.749 across their differing actual events; the smaller steps intentionally reduce instantaneous fitting. This is a useful candidate for a larger independent family/geometry test and future historical feature margin protection, not demonstrated general learning or release readiness. The drift certificate is for one fixed observed feature and local W only; no claim about other observations or evolving native representations.

Source SHA f050f366217028bd03c98fa7ce7054962d40855b6132c6b64cf945b510ba67e2; [raw gzip JSON](cam_phase57_native_margin_step_2026-12-28.json.gz) SHA 30e26b653e04e1aea549819ef66381c980a803d9edb8febbadb75b70c927253c; [independent audit](cam_phase57_native_margin_step_audit_2026-12-28.json) SHA 76fd015c774a72a49adfb6dcc4275f6da14793ae9fdf7364b9783f3e732be603. Unit3 passed.

## Research
- [Crammer et al., online passive-aggressive algorithms, JMLR](https://jmlr.org/papers/v7/crammer06a.html) and [multiclass ultraconservative online algorithms](https://www.jmlr.org/papers/v3/crammer03a.html): constrained margin steps; this is our scalar native CE-direction derivative, not their algorithm.
- [Normalization and effective learning rates, NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/file/c04d37be05ba74419d2d5705972a9d64-Paper-Conference.pdf).
- [STABLE adaptive drift control (2026 preprint)](https://arxiv.org/abs/2611.10655): related historical margin protection motivation; its distance classifier result does not prove a native SLL guarantee.

G3_tested=false; release_permitted=false.

Local CPU contract: 3372 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
