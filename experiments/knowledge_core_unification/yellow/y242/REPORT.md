# Y242 — coordinate interleaving protects against periodic physical erasures

**Detached transport candidate.** Three fresh seeds 11351/11353/11369, actual 48-source affine blocks packed by Y241 random-mask geometry calibration, two widths, three erasure fractions, four independent physical mask families, 144 method panels / 41,472 slot×mask outcomes. Exact same physical masks for raw and interleaved, no additional signal bytes, zero wrong recoveries, one focused deterministic layout/round-trip/known-erasure/owner check. Each cell out of 1,728 slot outcomes (correlated within pages).

| Physical mask | .25 raw→interleaved | .375 raw→interleaved | .5 raw→interleaved |
|---|---:|---:|---:|
|Uniform random|1728→1728|1728→1728|1728→1728|
|Contiguous burst|1728→1728|1728→1728|1728→1710|
|Two bursts|1728→1728|1728→1728|1728→1728|
|Periodic bit-reversed|1312→1728|1174→1728|944→1728|

Periodic structured erasures are materially improved without more signal coordinates; random is unchanged as expected, and one 50% burst case is worse. This is tested random-like layout permutation, not a worst-case/adversarial guarantee; deterministic layout-derived mapping and explicit codec/version metadata are required. No semantic remapping, no fact grant and no native activation. [Raw panels](results.json), [protocol](PLAN.md).
