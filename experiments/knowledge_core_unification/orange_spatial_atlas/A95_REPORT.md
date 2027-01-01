# A95 | Continuous orientation × duration/intensity conjunction in C64

Actual WISDM source gyro path and initial gravity produce orientation
via chronological rotor; actual elapsed time and angular dose form two
separately observed continuous scalar coordinates. Target is defined as
the product of independently measured endpoint-gravity similarity and
observed scalar similarity. Same participant/device transfer scheme,
six fresh panels, 1,536 pairs per split per panel. This measures a
specified joint physical relation, not inferred hidden semantics.

Fit spherical harmonic orientation and FPE scalar kernels independently,
CAL-select positive spectra and frequency scales; compose by direct
sum, explicit tensor product, or hybrid at fixed 64 real coordinates.
Product code has exact product-of-kernels law. 9×7 uses 63 + one zero
pad. Hybrid keeps two direct16-dimensional blocks and a32D interaction.

| C/control | mean within-device HELD RMSE | cross-device RMSE |
|---|---:|---:|
| exact analytical physical product | .01223 | .01206 |
| product16×4 | .11255 | .10534 |
| product4×16 | .09836 | .11179 |
| product9×7 | .07271 | .07813 |
| direct sum16+48 | .25858 | .24167 |
| hybrid16+16+32 | .11873 | .12406 |

The product captures the prescribed conjunction much better than the
additive sum; 9×7 selected best across these aggregate controls.
Still substantially worse than analytical physical source kernel,
not general semantic superiority. Hybrid compromises joint similarity
for exact numerical factor locality. Actual measured factor replacement
is recomposed numerically (not an externally observed hybrid state):
direct sum retains16 orientation/48 scalar coordinates respectively;
hybrid16/16, pure product no separately protected factor block.
Explicit orientation rotation acts on spherical factor of product,
30 geometry panel-method combinations, max numerical error ~1e-15, unit point
norm to roundoff. No new source knowledge, native or default activation.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_product_spatial_atlas --root /path/to/wisdm.
Source https://doi.org/10.24432/C5HK59 (pinned archive).
