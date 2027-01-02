# G15 — Ordered trajectory geometry on current timed local HKB maps

Inspired by [Chevyrev & Kormilitzin, signature methods](https://arxiv.org/abs/1603.03788). For a caller-supplied sequence of actual source regions and one observed entity, GOA projects each point into one reference chart using a separately calibrated stable-overlap map, preserving typed identity, time, context, source pins and calibration lineage. Moving entity cannot be among alignment FIT/CAL anchors. All timestamps must be strictly increasing and same scope/typed relationship. Missing/stale point or foreign/uncertified map refuses the entire signature rather than filling missing trajectory. Reference gauge fixes the orientation; signed area is not invariant to arbitrary gauge reflections. HKB times are explicit ticks, not implicitly seconds.

Bounded geometry: displacement, length, time interval, and selected local-plane antisymmetric iterated integrals, not the full quadratic tensor or a full Clifford algebra. For prefix displacement `a` and next piece `b`, compose area `A+B+0.5(a_i b_j−a_j b_i)` using Chen's identity; contiguous observed endpoints and clock required. Distinguishes traversal order of the same closed geometry while not claiming unique trajectory reconstruction from level-2 projection.

Actual HKB KnowledgeBody.read/Frame API on 12 controlled timed chart fixtures (six seeds, clockwise/reverse). Each 5 samples across independently rotated local charts; stable anchors fitted and independently validated; 60/60 projected points match within 2e−14, 12/12 signed area direction correct, same endpoint/length. One union current-frame requalification and exact refit of each map vs separate per-point qualification: **1,188→660 HKB calls**, exact 60 points and complete role/source lineage, median 1.75× CPU. No map/authority cache across requests. 4/4 contract tests incl missing time, fit leakage, map staleness and exact algebra.

## Real HAPT physical transition control

29 participants, six repeated participant-disjoint splits with one entire activity omitted. Same 14D feature budget, identical preprocessing/whitened nearest-neighbor/ridge search and independent CAL threshold, same FIT/CAL/HELD groups. Common endpoints + length + duration; six additional descriptors. Shuffled-area control changes only order-dependent areas, not common endpoint/length/duration. Actual human sensor sequences, not HKB-authenticated semantics.

| Feature | Known top-1 | Correct known admitted | Unknown refused | False unknown admits |
| --- | ---: | ---: | ---: | ---: |
| Local signed areas | 216/300 | 105/300 | 47/60 | 13 |
| Per-axis variation | 218/300 | 107/300 | 48/60 | 12 |
| Unordered covariance | 254/300 | 152/300 | 39/60 | 21 |
| Shuffled-order areas | 189/300 | 100/300 | 48/60 | 12 |

Ordered area contains measured temporal signal relative to shuffled area (+27 known top-1), but **no general superiority** over simple same-budget variation/covariance; covariance yields higher pure retrieval and more false unknown admissions. Keep path signature as an explicit ordered geometry operator, no default replacement of simple summaries. No native/neural benefit. HAPT source pin from existing exact reader; do not aggregate repeated participants as new independent subjects.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange_integration.test_trajectory_atlas -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_trajectory --hapt /path/to/uci-hapt.zip
```
