# HDC224 — fixed-width parity allocation under clustered interference

Same exact two initialized native HDC222 basis SHA, two new data seeds, 64/256/512 prototypes, 8 near prototypes per center, center cosines .90/.97, 1 or 2 train noisy antipodal pairs, held 3 pairs at noise .15/.45/.9; fixed total256 projected coordinates, fixed ridge alpha .1, no held choice. Aggregated **239,616 held examples per mode per head** across native bases and all conditions:

| Odd/even widths | invariant unique top1 | oriented unique top1 |
|---|---:|---:|
| 0/256 |203974/239616 (85.13%)|0|
| 64/192 |199874/239616 (83.41%)|207974/239616 (86.79%)|
| 128/128 |188788/239616 (78.79%)|204756/239616 (85.45%)|
| 192/64 |164056/239616 (68.47%)|201128/239616 (83.94%)|
| 256/0 |0|200158/239616 (83.53%)|

The 64/192 allocation had the best aggregate balanced score on this declared grid, NOT a universal optimum or selection for native default. Worst challenging grid slice (512 prototypes, rho .97, noise .9, 1 train pair): 64/192 gives invariant38.92% and oriented47.22%; 128/128 gives32.32% and44.66%. Thus HDC222 near-perfect easy synthetic result does not survive the near-collision regime; capacity and partition matter. No full language or source truth. The next test must keep a separate fresh dataset to avoid held-based partition selection.

[Raw evidence](HDC224_RESULTS.json), [preregistration](HDC224_PREREG.md). 2 component tests passed.
