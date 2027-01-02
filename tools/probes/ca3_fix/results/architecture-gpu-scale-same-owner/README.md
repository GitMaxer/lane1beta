# Stage59 — localize the Stage54 CPU/T4 token difference

At actual 8×512 physical geometry, acquire the same seed1979 on CPU inside the T4 host (Torch2.14.1+cu130), then perform **three full native 16-case panels on one acquired owner**, not separate learned models. Stock CPU, patched CPU non-regression, then real CUDA inference from exactly identical moved W/dense/sparse/clock. Same source, cases, initial weights and native training order as Stage54, vocabulary50257. Reversible three known device boundaries, no production changes; no CPU fallback. GPU free disposable environment deleted, active0.

| Measure | Stock CPU | Patched CPU | T4 same acquired owner |
|---|---:|---:|---:|
| eventful | 16/16 | 16/16 | 16/16 |
| exact target + EOS | 10/16 | 10/16 | 10/16 |
| decision sequences matching stock | 16/16 | 16/16 | 16/16 |
| rank and physical tick sequences matching stock | 16/16 | 16/16 | 16/16 |

CPU patch no-op 16/16 exact raw full rank and timing; CUDA read feature hashes differ 32/32 but decisions/ranks/timing remain exact. Migration exact W/dense/sparse/clock, actual pyr CUDA. Remote CPU independent training vs Stage54 local CPU: initial exact, W hashes differ every wave (build/host differences), dense bank and update counts exact all3, all16 decision sequences match, raw full rank receipts 0/16 exactly identical. The prior independent GPU-acquired model's four actor switches are **not reproduced by moving this CPU-acquired owner to GPU**. This strongly localizes the Stage54 behavioral divergence to acquisition/learned-state differences or their interaction with read dynamics, rather than a necessary hardware-only inference effect. Not a complete causal partition: no GPU-acquired owner moved back here. Next: matched reverse crossover or read W/dense-state source factorial, not architecture claim. Neither backend fixes the heldout role collapse.

Actual total 48 free / 438 eval ticks / 360 train ticks / 70 scored updates. Guard exit0, no failures or truncation, wall384.212s, RSS2041.914MiB, CUDA peak571.93MiB. Exact terminal owner checks all three panels. Raw stream, sanitized runtime receipt, audit and SHA256 available.
