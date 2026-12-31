# Y289 — decoder-gated zeros are often live recurrent state, not physical silence

Re-read exact raw Mesh activities already stored alongside projected decoder-gated vectors in Y268, Y272 and Y280 seed21911. No new native ticks. Current native code explicitly distinguishes final source zone≥0, recurrence −2, silence −1; stock SpikingLanguageLoop accepts final zonal winners only in its event mask. On a zero-zonal-winner tick, positive raw activity is recurrence, not a new qualified zonal event. The following is an observation-boundary diagnosis, not permission to treat recurrence as new evidence.

**9,248 previously recorded true ticks:** 5,944 had zero final zonal winners (and thus zero projected event feature); **4,952/5,944 (83.31%) nonetheless had nonzero raw Mesh activity**. Only 992 raw frames were actually all zero. Across 480 within-seed/sign reference entities, tick 4 had exactly one unique stock gated vector (zero) per cohort but every raw population distinct within its cohort. Tick 3 same. Tick 1 raw silence; tick 2 actual zonal event distinguishes sources. Thus prior reported phase collisions are specifically decoder observation collisions, not demonstrable erasure of recurrent physical knowledge. Preserve source-specific raw continuation separately without claiming a new event.

Exploratory conditional prediction on the existing Y272 pairs: use later actual recurrent-only raw projection at tick 7 to predict next true zonal event tick 8, compared with already observed zonal state tick 5. Same exact source/phrase splits, gain-local residual model and anchor-val-only ridge grid. Later state is a new physical observation two ticks later, not identical-time additional information.

| Seed | Last zonal intermediate / held MSE | Later recurrent intermediate / held MSE |
|---|---:|---:|
| 21701 | 1.454e−7 / 5.665e−7 | 1.667e−7 / 5.819e−7 |
| 21703 | 3.150e−7 / 3.340e−7 | 3.177e−7 / 3.314e−7 |
| 21707 | 4.608e−7 / 1.992e−7 | 4.509e−7 / 1.962e−7 |

No across-seed improvement from later recurrence. It carries distinguishable state, as expected from the native sparse recurrent recurrence, but does not produce reliable predictive superiority over prior genuine event. Y287 fresh capture diagnostic now includes actual recurrent targets/weights, initial population, per-tick chemistry and source histogram, allowing independent reproduction of every recurrent-only zero-zonal frame. No changes to original decoder event qualification, source proof, native chemistry, or physiological gates. No direct source retrieval claim. [Results](results.json), [analysis](measure.py).
