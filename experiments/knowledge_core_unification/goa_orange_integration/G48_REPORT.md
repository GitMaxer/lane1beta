# G48 – evidence-v2 requalification spot checks

Representative actual HKB controlled benchmarks rerun after central exact
Frame provenance / namespace hardening (G46; explicit map-id version
and early consistency check landed during these separate diagnostic
processes). These receipts are v2, not a legacy source admission. All
results and source-read counts agree with prior controls:
- G32 scoped context product432 exact rows, 6336→1584 actual calls,
  factor rows576 vs1904, median3.74× serial and1.18× eager.
- G35 union numerical reuse432 exact rows, repeated same map18→6
  rebuilds, six calls36→18, identical source reads. Median speeds
  1.32×/1.25×; distinct map case0.85× (no calls saved by numerical
  reuse). Shared-host timing varies; no general latency claim.
- G45 translation nuisance6/6 maps admitted,144/144 held
  displacements, max error1.51e-16; no nuisance6/6 decline no gain.

Versioned digest and exact live re-read are required even when old
numeric coordinates or prior benchmark rows appear identical. No
historical source receipt automatically authorizes the current schema.
