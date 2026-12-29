# Synthetic stress test of the role tensor

These are controlled unit vectors in 64 dimensions. No Ziwago instance, speaker or learned vocabulary enters this diagnostic. It measures the address kernel and interference in the weighted contraction. It cannot establish the memory capacity or speech quality of a trained organism.

Eight roles per event. Each cell has 128 sampled queries with replacement. The last role is requested. In repeated mode the first two roles form a Cartesian product. Either alone occurs in 8 or 32 rows. Together they are unique. Perturb each cue by an exact angle in a random orthogonal direction. At 40° the intended row necessarily fails the .80 minimum cosine. A 40° rejection is expected by construction. A fallback leaves speech to the native route.

Mass is the median normalized weight on the chosen row. Cosine is the median alignment with the clean target code. Both use addressed cases only. An empty denominator is marked with a dash. The clean input vectors are random and approximately orthogonal, unlike many real lexical codes.

| Events | Cues | Angle | Count | Correct | Wrong | Ambiguous | Missing | Mass | Cosine |
|---|---|---|---|---|---|---|---|---|---|
| 64 | unique | 0 | 1 | 128 | 0 | 0 | 0 | 0.99426 | 1.00000 |
| 64 | unique | 0 | 2 | 128 | 0 | 0 | 0 | 1.00000 | 1.00000 |
| 64 | unique | 15 | 1 | 128 | 0 | 0 | 0 | 0.99164 | 1.00000 |
| 64 | unique | 15 | 2 | 128 | 0 | 0 | 0 | 1.00000 | 1.00000 |
| 64 | unique | 30 | 1 | 128 | 0 | 0 | 0 | 0.97813 | 0.99999 |
| 64 | unique | 30 | 2 | 128 | 0 | 0 | 0 | 0.99999 | 1.00000 |
| 64 | unique | 35 | 1 | 128 | 0 | 0 | 0 | 0.96444 | 0.99997 |
| 64 | unique | 35 | 2 | 128 | 0 | 0 | 0 | 0.99998 | 1.00000 |
| 64 | unique | 40 | 1 | 0 | 0 | 0 | 128 | — | — |
| 64 | unique | 40 | 2 | 0 | 0 | 0 | 128 | — | — |
| 64 | repeated | 0 | 1 | 0 | 0 | 128 | 0 | — | — |
| 64 | repeated | 0 | 2 | 128 | 0 | 0 | 0 | 0.99881 | 1.00000 |
| 64 | repeated | 15 | 1 | 0 | 0 | 128 | 0 | — | — |
| 64 | repeated | 15 | 2 | 128 | 0 | 0 | 0 | 0.99821 | 1.00000 |
| 64 | repeated | 30 | 1 | 0 | 0 | 128 | 0 | — | — |
| 64 | repeated | 30 | 2 | 128 | 0 | 0 | 0 | 0.99505 | 1.00000 |
| 64 | repeated | 35 | 1 | 0 | 0 | 128 | 0 | — | — |
| 64 | repeated | 35 | 2 | 128 | 0 | 0 | 0 | 0.99217 | 1.00000 |
| 64 | repeated | 40 | 1 | 0 | 0 | 0 | 128 | — | — |
| 64 | repeated | 40 | 2 | 0 | 0 | 0 | 128 | — | — |
| 1024 | unique | 0 | 1 | 128 | 0 | 0 | 0 | 0.90803 | 0.99998 |
| 1024 | unique | 0 | 2 | 128 | 0 | 0 | 0 | 0.99999 | 1.00000 |
| 1024 | unique | 15 | 1 | 128 | 0 | 0 | 0 | 0.87529 | 0.99996 |
| 1024 | unique | 15 | 2 | 128 | 0 | 0 | 0 | 0.99998 | 1.00000 |
| 1024 | unique | 30 | 1 | 128 | 0 | 0 | 0 | 0.72196 | 0.99970 |
| 1024 | unique | 30 | 2 | 128 | 0 | 0 | 0 | 0.99986 | 1.00000 |
| 1024 | unique | 35 | 1 | 128 | 0 | 0 | 0 | 0.61823 | 0.99925 |
| 1024 | unique | 35 | 2 | 128 | 0 | 0 | 0 | 0.99963 | 1.00000 |
| 1024 | unique | 40 | 1 | 0 | 0 | 0 | 128 | — | — |
| 1024 | unique | 40 | 2 | 0 | 0 | 0 | 128 | — | — |
| 1024 | repeated | 0 | 1 | 0 | 0 | 128 | 0 | — | — |
| 1024 | repeated | 0 | 2 | 128 | 0 | 0 | 0 | 0.99366 | 1.00000 |
| 1024 | repeated | 15 | 1 | 0 | 0 | 128 | 0 | — | — |
| 1024 | repeated | 15 | 2 | 128 | 0 | 0 | 0 | 0.99109 | 1.00000 |
| 1024 | repeated | 30 | 1 | 0 | 0 | 128 | 0 | — | — |
| 1024 | repeated | 30 | 2 | 128 | 0 | 0 | 0 | 0.97701 | 0.99999 |
| 1024 | repeated | 35 | 1 | 0 | 0 | 128 | 0 | — | — |
| 1024 | repeated | 35 | 2 | 128 | 0 | 0 | 0 | 0.96346 | 0.99997 |
| 1024 | repeated | 40 | 1 | 0 | 0 | 0 | 128 | — | — |
| 1024 | repeated | 40 | 2 | 0 | 0 | 0 | 128 | — | — |

The factor array alone uses 1,024 × 8 × 64 binary64 entries, or 4 MiB. Temporary buffers, vocabulary and runtime are additional. A hypothetical dense 64⁸ array would require 2 PiB at the same precision. No dense tensor is allocated. The present implementation still scans the event rows. The comparison is against literal dense materialization, not a claim about optimized indexes.

Reproduce with NumPy from the repository root.

    python -m tools.probes.frontier_role_space_scale --out SCALE.md
