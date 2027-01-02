# Per-reduce weighted degree cache: independent exactness, negative aggregate

Frozen fresh protocol: seeds 106101/106107, 200 actual HKB maps per criterion, residual n×200/1000/5000, 16,200 matched rows. Logical work only; not CPU/ATP. Current view, graph, quotient row parity and witness audit are included. Cache query lazily compiles positive/complement weighted sums, atomic decrease subtracts from compiled affected watchers and invalidates zero-cap rows. Count reduction preserves frozen avail within a pass (pending decreases applied together at boundary); support delta updates immediately. No QC transfer of k3 support rule.

All four test groups passed: exhaustive n≤4 small caps/decreases, multiword 512 update/cutoff, 511 actual row subsets, 36 fresh maps. Microbench over repeated changes: active minimum vs cache minimum work 17.343M→17.577M (+1.35%) one wave; 61.838M→20.138M (−67.43%) four; 106.792M→22.940M (−78.52%) eight. This does not imply actual search benefit.

Actual strongest count comparison (each 200 cases, count minimum cache vs prior best relevant):
- k3 n×200: 79 complete, size 3056, work 1.598M vs old auto 85/3058/1.579M (generic half 105 complete).
- k3 n×1000: 172/4377/4.328M vs active min 176/4377/4.271M.
- k3 n×5000: 192/4468/9.381M vs active min 194/4469/9.031M.
- QC n×200: 70/2965/1.549M vs old auto 82/2975/1.533M (generic half 110 complete).
- QC n×1000: 167/4480/4.682M vs old auto 168/4486/4.553M.
- QC n×5000: 181/4558/13.614M vs old auto 181/4564/13.156M.
- k3 high support-delta cache-min 187/4481/11.073M vs active-min 188/4481/10.889M; stronger count remains preferred.

Cache repeatedly rebuilt across distinct reduce calls; actual watcher/update charges and compile overhead dominate as compared with artificial long in-place sequences. Preserve negative result, no default. Full records WEIGHTED_DEGREE_CACHE_BENCHMARK.json, micro DEGREE_CACHE_MICRO.json. No epistemic promotion: all relaxed witnesses hypotheses.
