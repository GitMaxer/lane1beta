# P189 — CONFIRMED native coincidence population forward/adjoint inconsistency

Current immutable Wave16 runtime. `CoincidenceLanguageLoop.cortical_features` normalizes population[384:512] when norm>1e-6. `scalable_events.encode` leaves it unnormalized; `local_credit` uses raw population cotangent. This is a concrete map/transpose inconsistency, not speculative architecture. Two fresh actual physical owners, 240 ticks, 24 eventful source frames/windows, actual prior feature, onset/continuation, 4/8/12 ticks. Independent differentiable local reference with fixed real final-source mask; no global BPTT, no runtime perturbation.

| Seed | Eventful windows | Max stock feature error | Max corrected | Max stock gradient relative error | Max corrected |
|---|---:|---:|---:|---:|---:|
|10941|12|0.714519|8.9407e-08|3.30653|3.91465e-07|
|10943|12|0.834275|8.9407e-08|3.03149|3.30975e-07|

Both gates PASS. Maximum feature deviation 0.834275→8.94e−8; max relative gradient error 3.3065 (330.65%)→3.92e−7. The corrected local cotangent is `(g−u*(u·g))/||raw||` if native norm>1e−6, otherwise identity; forward uses same threshold. All actual physical windows included, exact rollback. P190 runs matched actual native full representation/mesh training with process-local corrected adapter; this proof alone does not establish improved acquisition. Unsupported alternative architectures remain guarded. No runtime/default change.
