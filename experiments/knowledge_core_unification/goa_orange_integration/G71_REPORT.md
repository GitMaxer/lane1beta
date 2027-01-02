# G71 — active local precision refinement, small held benefit
Same source-observed prefix callback, initial 27 bits, round of three
facet-bit increments. Active selector sees only current closed
interval and unresolved linear/ball constraints, not unrevealed data.
All strategies stop immediately on strict certificate. Tests confirm
nested prefixes, same-prefix selection, cap and rejection of non-nested
responses. 864 held candidates, six fresh actor-disjoint folds,
actual MHEALTH descriptors, simulated exact prefix observations.

| Budget | Uniform strict / mean bits | Static strict / mean bits | Active strict / mean bits |
|---:|---:|---:|---:|
|27|382 / 27.00|382 / 27.00|382 / 27.00|
|54|586 / 38.93|603 / 38.93|612 / 38.86|
|108|767 / 50.54|769 / 50.24|776 / 49.76|

No false strict decisions against full descriptor oracle. Active gains
9/864 at 54 and 7/864 at 108 relative to strong static, slightly lower
bit and callback count (3.53 vs 3.58 callbacks/candidate at max budget).
CPU 6.78 vs 6.13s, small gain not sufficient for automatic default.
Uniform initial precision and early strict stop are stronger evidence
than complex priority. Callback is simulated local observation, not
HKB read savings; no source or native authority. Preserve optional
active policy for more expensive/refinement-sensitive tasks.
