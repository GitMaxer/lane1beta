# Y367 — monotone plasticity in factor coordinates
All seven actual physical histories available (three Y333 16-source + both arms of first two Y345 32-source owners) qualify, 2,883,584 intermediate represented coordinates match direct monotone numerically (max2.71e-14), identical repair/fallback counts, max actual read difference7.33e-15. Independent audit materializes each represented dense state and certifies actual prior coordinate absolute error, actual local field norm and new target error, maximum errors <=3.22e-15. All factor steps, no dense fallback on these actual source histories. Four generated scale/hard controls qualify (9,973,760 intermediate coords, max7.78e-15); near-dependent/duplicate history switches from factor6 to dense18 as required.
| actual history rank | operator bytes dense→factor | same geometry/rows/labels total | full acquisition speed vs direct Y360 |
|---|---:|---:|---:|
|32 (16 sources)|65,536→8,192 (−87.5%)|212,992→155,648 (−26.9%)|5.56–7.63×|
|64 (32 sources, partial)|65,536→16,384 (−75%)|376,832→327,680 (−13.0%)|6.39–7.13×|

Compared with already vectorized QR dense Y366, factor acquisition is1.26–1.79×. Read is slower than strong dense kernel: 1.28–1.44× at rank32 and2.03–3.47× at rank64. Use for compact acquisition/archive; dense materialization may help high-frequency reads, at memory cost. No native runtime acceleration or new ticks. [16-source](actual16.json), [32-source partial](actual32_partial.json), [generated](scale.json). One factor/fallback unit check passed. Third 32-source owner pending. Numerical not bitwise.
