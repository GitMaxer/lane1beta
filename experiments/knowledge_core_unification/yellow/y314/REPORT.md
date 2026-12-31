# Y314 — target-free disjoint anchor drift correction (first owner)

Native primary Y295 owner22101, exact archived trajectory, no new physical ticks. Fit a single translation from four opposite-group sources at training template0. Evaluate two paraphrases of four entirely disjoint sources. No fact values or decoder fitted coefficients in the transform. Both aligned and shuffled learning, and no-write, have nearly identical outcome.

| No-write phase B | old held | new held |
|---|---:|---:|
| Uncorrected geometric drift energy | 50.66924 | 50.67008 |
| Residual geometric drift energy | .0710308 | .0710238 |
| Fraction removed | 99.8598% | 99.8598% |
| Natural factual MSE | .755419 | 1.075305 |
| Disjoint anchor factual MSE | .147870 | .169636 |
| Initial factual MSE | .165009 | .152257 |
| Reverse translation MSE | 2.542390 | 3.160271 |
| Stale phase-A correction MSE | .142908 | .175979 |

Physical common drift dominates this owner's feature shift. Target-free anchor subtraction recovers most output stability without resetting physical time, but the new group's error remains above initial +.01: strict gate fails in all three actual arms. Stale correction is somewhat better for old yet worse for new: cannot select by held scores. The result is a detached transformation of physically observed rows, **not** a native runtime mechanism, source recall, learning, or proof of generalized nuisance invariance. Need the two fixed independent owners and a prospective physical protocol before any live hook. [Full receipt](seed22101.json), [fixed protocol](PROTOCOL.md).

## Independent second fixed owner22103
No-write B old/new raw geometric drift 53.80546 / 53.88584 → .0377842 / .0493983 (99.93% / 99.91% removed). Natural MSE 8.773124 / 8.090475 → .137808 / .130835 vs initial .147798 / .131157. Reverse 34.922266 / 33.583147; stale phase-A 1.804021 / 1.624487. All six phase-B arm/group gates pass on this owner, but aggregate fixed gate 1/2 owners, final owner pending. Detached, physical efficacy not established. [Receipt](seed22103.json).

## Third independent owner and full fixed outcome
22107 no-write B old/new geometry reduction 99.648% / 99.632%, factual MSE .702765/.676846→.118900/.171275 (initial .118613/.161771). All six phase-B arm/group gates pass. Across the three owners, common shift removal 99.63–99.93% but strict qualification **2/3**, first owner's new-group failure remains. Use as evidence of shared geometric drift, not a general correction policy or live learning claim. [Third receipt](seed22107.json).
