# P193 — Native budgeted versus hard onset margin, full long trial

12 paired native arms, 3 predeclared owners (10649 exposed qualified,10831 exposed partial,10971 fresh). All old16 then new12, original full50,257 candidate vocabulary, exact matched checkpoint and RNG, W-only local update. Protect target-vs-EOS prior old trained event feature, not misleadingly all competing tokens. 11,562 actual physical ticks. Initial abandoned OOM10649 not counted; complete exact replay and all arms counted once.

| seed | arm | initial old/held | new12 / held | final old / held | actual W events |
|---:|---|---|---|---|---:|
| 10649 | budget | 4/4 +2/2 | 2/8 +1/8 | 1/4 +1/2 | 129 |
| 10649 | hard | 4/4 +2/2 | 6/8 +3/8 | 4/4 +2/2 | 132 |
| 10649 | normmatch | 4/4 +2/2 | 3/8 +2/8 | 0/4 +0/2 | 129 |
| 10649 | stock | 4/4 +2/2 | 2/8 +1/8 | 0/4 +0/2 | 123 |
| 10831 | budget | 2/4 +1/2 | 0/8 +0/8 | 0/4 +0/2 | 130 |
| 10831 | hard | 2/4 +1/2 | 1/8 +0/8 | 2/4 +1/2 | 122 |
| 10831 | normmatch | 2/4 +1/2 | 0/8 +0/8 | 0/4 +0/2 | 124 |
| 10831 | stock | 2/4 +1/2 | 0/8 +0/8 | 0/4 +0/2 | 131 |
| 10971 | budget | 2/4 +1/2 | 0/8 +0/8 | 2/4 +1/2 | 119 |
| 10971 | hard | 2/4 +1/2 | 2/8 +0/8 | 2/4 +1/2 | 119 |
| 10971 | normmatch | 2/4 +1/2 | 0/8 +0/8 | 0/4 +0/2 | 116 |
| 10971 | stock | 2/4 +1/2 | 2/8 +1/8 | 0/4 +0/2 | 113 |

**Conditional positive signal on exposed qualified 10649:** strict nondecreasing protection yields **6/8 new +3/8 held while preserving all old4/4+2/2 held**, vs stock2/8+1/8 held and old0/0, budget2/8+1/8 & old1/4+1/2, budget normmatched stock3/8+2/8 & old0/0. Hard plus 12 waves overcame previous P176 six-wave lack of new acquisition. But held3/8 falls short of gate6/8 and no fresh old-qualified seed; 10831/10971 retained only their initial partial2/4+1/2 hard and new1/8 or2/8 held0. No production/semantic promotion.

All hard old target-EOS declines ≥−9.54e-7 actual rounding, no infeasible projections. Budget allows floor reserve and can consume old margin, not equivalent to hard. Normmatched arm matches budget projection ratio (not strict hard ratio); reported total applied norm sums correction operations, not true combined per-step norm. Hence strong causal suggestion in matched fixed-source trajectory, not attribution to total energy. P250/P251 propose actual global-rival projection with correct geometry/matched norm and independent new corpus; P249 fresh acquisition screening. No active runtime change.
