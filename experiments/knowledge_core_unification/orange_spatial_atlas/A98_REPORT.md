# A98 | Portable source-bound intrinsic spherical chart

A93 trained positive spectral bands and mixture coefficients. A98 stores
all learned degree weights and explicit nested metric mixtures in a
canonical SSC1 chart wire (936–961 B), binding exact published A93
calibration result hash and panel identity. This is recorded provenance,
not independent source authentication. Geometry encodes actual observed
directions and amplitudes from separately supplied DirectionObservation;
the numeric C payload does not contain atom IDs. Endpoint observations
are real WISDM values, constructed multi-atom mixtures are numerical
groupings, not actual simultaneous scenes.

144 actual-source mixture groupings across six panels:
* 288/288 exact numeric prefixes (64→256→512), 144/144 cold independent
  process C512 payload reconstructs bitwise; 144 atom delete/restore
  sequences exact under canonical re-sum.
* 144 stale source checks and 144 attempts to treat rotated candidate as
  observed geometry refused.
* Direct C512 rotation from FP32 wire vs independently re-encoding
  rotated observed components max discrepancy 2.384e-7. Weighted
  mixture kernel against independently calculated Legendre kernel
  max discrepancy 2.632e-6 (FP32 accumulated mixture).
* Linear source superposition has no guaranteed per-atom protected
  coordinate region. Source change commits a fresh exact canonical
  sum instead of claiming subtract/add roundoff equals source bytes.

A RotatedCandidate carries original source pin and explicit transform
but is never accepted by the source-geometry verifier. User/source
authorization, geometry and receiver remain separate. No runtime or
default activation. Exact cold proof here same numerical environment.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_spherical_source_chart --root /path/to/wisdm.
Source https://doi.org/10.24432/C5HK59 (pinned archive).
