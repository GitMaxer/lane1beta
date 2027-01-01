# HDC187 — exact bounded noisy four-factor search

64 synthetic controlled binary composition queries, two independent seeds, D512/n16 and D1024/n32, Hamming radius0,8,32,64. All 64 exact full matching tuple sets and verified factors vs exhaustive pair search; two component tests cover explicit ambiguity, foreign/missing source proof, candidate/index caps, malformed domain and immutable mapping. Corruption flips exactly the declared radius; no estimate of true radius/authority from a noisy vector.

| Geometry | Radius | Median exact full candidate comparisons (vs all) | Median query speedup vs exhaustive same-code scan |
|---|---:|---:|---:|
|512/16|0|1/65,536|31.60×|
|512/16|8|1/65,536|12.46×|
|512/16|32|53/65,536|3.32×|
|512/16|64|16,246/65,536|0.77×|
|1024/32|0|1/1,048,576|162.66×|
|1024/32|8|1/1,048,576|65.46×|
|1024/32|32|1/1,048,576|9.00×|
|1024/32|64|1,289.5/1,048,576|4.95×|

Prep timing and index posting counts in raw JSON, excluded from query speedup. More blocks increase index storage and lookups; high damage/low width becomes slower. Exact tuple metadata remains preferable when known. A geometry-only candidate does not grant source truth. Not a native language model result.
