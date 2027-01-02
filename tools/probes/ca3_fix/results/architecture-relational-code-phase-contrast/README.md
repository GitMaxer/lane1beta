# Stage116 — novel code phase leakage is not nearest-STOP geometry

Native CPU 2391 neutral, exact source runtime, torch, initial/final raw32/32, all three train schedules/credits/W/bank/clock, exact owner restore. Observed all 16 actual first-free decoder features and legitimate teacher continuation with one recovery window. All first feature hashes match prior Stage113 acquired and true-fit reads. No W fit, no heldout training. Heldout teacher prefixes are solely evaluation of legitimate STOP.

| Actual crossed heldout (12) | Result |
|---|---:|
| First available / teacher STOP available | 12 / 12 |
| Legitimate teacher STOP correct | 12/12 |
| Nearer TRAIN STOP than TRAIN first | **0/12** |
| Median nearest first / STOP cosine | .960004 / .919506 |
| Nearest wrong target TRAIN first > nearest correct | 5/12 |
| Baseline target−EOS median | +.454123 |
| Prior actual true fit target score shift (median) | −.207646 |
| Prior actual true fit EOS score shift (median) | +.417938 |
| Prior actual true fit target−EOS median | −.203674 |
| Baseline → prior true fit heldout exact | 6→0/12 |
| Prior true fit immediate EOS | 12/12 |

Same 18-token and 21-token strata each show 0 nearer STOP. Same source regime differs from Stage112/115 crossed context geometry: proximity alone cannot explain this second EOS leakage. The actual learned decoder boundary moved toward EOS despite first feature similarity to TRAIN first and legitimate heldout STOP already correct. This makes preserving the EOS column while satisfying true first/STOP inequalities a concrete prospective test (Stage117 detached feasibility and Stage118 native). No assertion that physical source-phase geometry is irrelevant generally. 32 completed free observations, 430 evaluation ticks, 363 training ticks, 66 actual updates.

Reproduce: `python probe.py --assets /path/to/assets --seed 2391 --arm neutral`, with the same repository root PYTHONPATH and guard; `python audit.py /path/to/receipts`.
