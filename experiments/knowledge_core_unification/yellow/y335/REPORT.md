# Y335 — guarded incremental protected span, actual receipt parity
On three exact actual Y330 owners, 9 matched physical arms (144 chronological decisions and updates), rank16, no fallback on these independent rows. Equal ranks/update decisions to full SVD; max dense M coordinate difference3.03e−14, held read2.34e−14, protected old drift1.20e−14. Actual span-only elapsed reduction1.72–4.46× vs repeated SVD (small-n noisy). First fresh Y333 owner at doubled rank32, 96 observed chronological decisions across3 arms, no fallback; max dense coordinate diff1.33e−13, span-only 3.56–4.30×. No new ticks for these comparisons.
Generated fixed independent rows (median3, one BLAS thread) comparison:
| width / rows | full SVD repeated | full QR repeated | guarded incremental | vs SVD | vs QR |
|---|---:|---:|---:|---:|---:|
| 256/128 | .1912 s | .0520 s | .00588 s |32.5×|8.86×|
| 512/256 |1.913 s|.6414 s|.02899 s|66.0×|22.1×|
| 1024/256 |3.236 s|1.279 s|.04219 s|76.7×|30.3×|
Generated projectors max absolute error<=1e−15; adversarial near-dependency uses permanent original SVD fallback, duplicates/full rank safe. Source original rows retained; no whole-organism acceleration estimate, not bitwise equivalence. [Actual and scale](results.json), [first doubled native receipt side calculation](seed23101.json).

Second doubled-source actual owner23103, rank32 across all3 arms, no fallback, max dense M coordinate difference3.98e−14, span-only3.35–3.78× vs repeated SVD. [Actual side calculation](seed23103.json).

Third doubled-source actual owner23107 rank32, no fallback, max dense M coordinate difference8.40e−14, component span-only3.50–4.01×. Three doubled fresh owner side checks complete. [Actual side calculation](seed23107.json).
