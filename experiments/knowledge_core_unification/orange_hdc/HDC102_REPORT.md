# HDC102 — data-dependent exact bipolar identity binding

Four independent archived actual HDC06/HDC12 seed cohorts, plus dependent HDC22 seed8921 identity arm. All train A6 correct physical ONSET/STOP and actual observed B0 train onset SHA verified. No answer/id label fit, no held fit, fixed one new identity sign mask. Coordinate descent achieves exact sign code, unchanged within-source Gram (<1e−12), old anchor untouched. Train loss (sum squared normalized cross products) fixed .179–1.686, bank .0168–.0389, greedy .000011–.000258. Actual CPU design roughly25–40ms with bank64 and 4 sweeps under other jobs.

Median held-vs-held mean absolute cross cosine (five archive panels, four independent seeds):

| Actual archived checkpoint | Raw context | Fixed identity | Train-selected bank64 | Greedy train | Coordinate-permuted train sham |
|---|---:|---:|---:|---:|---:|
| A6/B0 |.44381|.21149|.02162|.00173|.12064|
| B1 |.39492|.07920|.03738|.02818|.07322|
| B3 |.38684|.08264|.04123|.04547|.06663|

Greedy B3 lower than fixed in all four independent seed archives, but bank better than greedy on 8923 and 8981, and permuted sham better on 8923. Thus no universal advantage, clear loss of original fit as physiology changes. Single coordinate-adapted mask prospective native fork HDC103, frozen before B, compare exact same reference A and B teacher schedule; no runtime rekey of learned identity. Same-source norm and Gram exactly conserved, no novel semantic authority. Geometry is not learned behavior, even strong separation did not protect actual HDC22 B3.
