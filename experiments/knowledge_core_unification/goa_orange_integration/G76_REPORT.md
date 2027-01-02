# G76 — exact vectorized oriented triangular codec
Vectorize dyadic child choice and signed affine path composition
across active facets. Tie rule, child codes, exact vertices and
canonical source receipt unchanged. Scalar retained for small
inventories; vectorized engine explicit opt-in. 432 actual HKB current
issue/cold pairs per arm, 2,304 pure codec pairs, exact equality all.
Alternating timing order, same source reads/bytes and wire.
Boundary and near-simplex, arbitrary mixed depths, 0–16 depth tests.

| Facets / depth | Scalar→vectorized issue+cold | Speed |
|---|---:|---:|
|9/12|6.98→7.08ms|0.99×|
|24/12|11.25→7.50ms|1.50×|
|64/12|24.74→10.18ms|2.43×|
|64/16|30.08→11.32ms|2.66×|

Aggregate actual current round trip 1.63×; local codec 2.24×;
64 facets depth16 local 8.94→2.25ms, 3.97×. Small 9-facet
negative control (vectorized marginally slower) means explicit
size-aware dispatch, not blanket default. This offsets G74
large-inventory cost but not a whole organism, HKB read, source
authority or native semantic benefit.
