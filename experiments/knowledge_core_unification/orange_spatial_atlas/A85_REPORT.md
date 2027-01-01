# A85 | Ordered local continuous path signature: measured after-direction

Use a time-augmented integrated six-channel sensor path (7 axes), level-2
logsignature represented by seven integrated increments and 21 local
antisymmetric areas. Chen/BCH composition for two observed path fragments:
(a,A) ⋆ (b,B) = (a+b,A+B+(a bᵀ−b aᵀ)/2). This is bounded local
noncommutative geometry, not a full tensor or Clifford algebra.
Inspired by https://arxiv.org/abs/1603.03788 and
https://arxiv.org/abs/2311.12214, not a reproduction.

Actual HAPT 174 transitions from 29 participants, observed before+motion
only, target separate after-accelerometer normalized direction (partial
proxy, not true pose). Three fresh participant-disjoint splits,
12 FIT / 7 CAL / 10 HELD each, reusing the 174 source records. Matched
64-dimensional receiver input, same CAL ridge grid, explicit first-level,
swapped/reversed/shuffled controls, DCT, moments, PCA64, random phase FPE.
Same before mean and terminal observed motion anchor for signature arms,
no after target in input. The apparent forecast is a near-terminal
observation, not a future environmental law.

All 522 source evaluations (174×3) satisfy numeric Chen composition
tolerance; mean swapped-order logsignature displacement 4.676.
However actual HELD normalized-direction chord error (mean over seeds):

| C / control | chord error |
|---|---:|
| Terminal motion sensor mean | .09321 |
| First-level + anchor | .09254 |
| Full logsignature + anchor | .10434 |
| Swapped order | .10559 |
| Reversed order | .10549 |
| Shuffled order | .11261 |
| DCT64 | .11058 |
| Moments64 | .11789 |
| PCA64 | .11261 |
| Signature FPE64 | .20743 |
| DCT FPE64 | .24780 |

No useful order-specific advantage on this target: areas increase
expressivity but not reliable prediction. First-level is near terminal
baseline; FPE degrades. Do not select higher-order geometry by
mathematical expressiveness alone. A86 tests actual withheld early-motion
future sensor windows, while preserving terminal inputs in order controls.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_ordered_signature_atlas --hapt /path/to/uci341.zip.
Source https://doi.org/10.24432/C54G7M (pinned archive).
