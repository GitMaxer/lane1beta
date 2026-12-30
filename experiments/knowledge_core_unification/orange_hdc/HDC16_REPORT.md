# HDC16 — opt-in exact vectorized strict source window

Integrates HDC14 canonical validator as explicit experimental `validator="vectorized"` of HDC10 read-only window; default remains scalar. Same full pre/post checks, source SHA, rows, exact ranked tuple and receipt, object/thread gate, stale invalidation. 24 native DHT instances with controlled synthetic resident code inventory, new four seeds; 4,032 queries per mode exact across scalar bitmap/vectorized bitmap/scan-only; 72/72 stale writes refused. Comparisons include separately opened windows, all validation and scoring. Source checks remain intact, no concurrency or semantic authority.

| residents/distribution | 8 queries scalar bitmap/vectorized | 32 | 128 | 128 scan-only/vectorized |
|---|---:|---:|---:|---:|
|256 IID|1.79×|1.27×|1.24×|3.30×|
|256 clustered|1.32×|1.25×|1.03×|2.08×|
|2048 IID|1.39×|1.43×|1.33×|4.60×|
|2048 clustered|1.27×|1.25×|1.20×|2.64×|
|9600 IID|1.74×|1.62×|1.44×|3.16×|
|9600 clustered|1.40×|1.27×|1.02×|1.62×|

Largest clustered query window barely benefits vs scalar bitmap. Optimization useful when validation dominates, not a universal speed claim. Candidate next: actual physiological resident DHT audit on disposable native HDC12 owners; measure exact and approximate retrieval on real addresses and collisions. No shared native defaults modified.
