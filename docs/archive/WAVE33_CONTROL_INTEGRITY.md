# Wave33: control-state and numerical integrity

Base: `2f5e76a25d0b5820d60088ec9c6dff0ae8742549`.

## Concrete defects and bounded corrections

- **Zone identity collision.** Labels `("x", "x", "zone:0:x", "zone:0:x#1")` previously yielded a shared key for physical zones 0 and 2. That overwrites independently measured sigma and actuator telemetry. Generated index-qualified keys now avoid *every* original label and every allocated key, preserving the original keys whenever there is no collision. The native homeostasis test covers four independent zone measurements and both regulatory directions. Ambiguous historic state cannot be reconstructed; this is prevention, not recovery of already merged measurements.
- **Action credit admission.** A matched restored ticket could contain NaN predicted value, invalid action, malformed features or reversed plasticity. Settlement could consume the ticket, corrupt weights and emit an invalid reward-prediction error to its caller. A matched ticket now validates the frozen credit fields and materialized finite candidate updates before applying writes or consuming the ticket. An unmatched ID is still an inert no-op. No chemistry kinetics, reward-delivery ownership, learning rule, or default gate activation changes.
- **Homeostasis admission.** A mutable/restored zero reference interval, nonfinite measurement, invalid timer, reversed control factor, or overflowed elapsed exponent could previously consume a controller tick or update some actuators before raising, or propagate invalid state. The controller now validates mutable configuration and relevant scalar observations, rejects duplicate object identities, plans elapsed clock and factors before writes, and retains the original physical formulas. This is not a general rollback for arbitrary corrupted tensor payloads or exceptions from downstream scaling.
- **Limbic normalization.** A finite representable FP32 input can have an overflowing norm. Previously dividing by that norm removed its direction, and cosine repeat detection could fail on the same input. Rescale only the overflow case; preserve the ordinary normalization expression. Regression compares one-hot unit vectors with the same direction at the largest finite FP32 magnitude, including conditioning and repeat recognition.

## Scientific boundaries

No GPU, no checkpoint/weights changes, no G3 native acceptance, no language performance claim. These are control admission and numerical consistency fixes. The existing scalar local criticality compatibility API is not evidence that its scalar heuristic is a branching-process estimate; do not activate any speculative new live feedback regulator based on it. Remaining pathological internal state should be diagnosed with explicit validity and rollback rather than silently sanitized.

## Verification

- 153 targeted CPU regression tests passed (including 15 Wave33 cases).
- Separate baseline/candidate process comparison: five mixed-sigma and elapsed-cadence controller calls with duplicate ordinary labels, alternating write switches, and ten contextual gate steps. Complete data-only runtime SHA matched for controller, each of three physical columns, and gate. These are small fixtures, not a G3 or end-to-end performance benchmark.
