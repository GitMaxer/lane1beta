# V34 — компактное представление обратимого оператора V33

**Инженерный результат**, нативной активации нет (V33 adaptive CAL/held FAIL). Сохраняем точный fixed signed matching 32 координатных пар, and polar correction Δ=J'-J0. Для rank≤8 skew perturbation C, polar update отличается от base в span low-rank perturbation and its transpose, rank≤16. На фактических матрицах V33 adaptive/deranged оба rank16. Реализованы две формы:

1. Fixed sparse pair + factorized residual L64×16 R16×64: 2048 persisted floats vs 4096 dense. Tail singular ~2e−15, численное восстановление errors≤7.8e−16.
2. Так как Δ skew, row/column space совпадают, хранится один orthonormal basis U64×16 + upper triangle K16×16, Δ=U K Uᵀ. Это **1144 persisted floats вместо4096**, уменьшение 72.07%; малый runtime K256 и 64 integer pair indices отдельно учитываются (не занулять accounting). Adaptive и deranged same rank/cap/storage. Реальное восстановление ≤9.99e−16 and skew/orthogonality errors≤9e−16. Fixed rank0, достаточно только пары, no residual floats active. Никакого отброса информации на проверенных операторах в пределах floating-point arithmetic.

На всех 96 exact actual source input q из V29 для каждой матрицы оба compact формы дают **96/96 побайтно точных float32 source-transport outputs** и hash совпадает с исходным V33 detached result, 288/288 на форму (576 joins total). Это не нативный эксперимент, но substantive storage optimization без потери представления. 4/4 tests, independent factor reconstruction and source digest audits PASS; deterministic replay exact raw7327b174… / cc544d25…; exact original V33 joins. Внешний 64D интерфейс фиксирован. Не считать adaptive "разрешённым" только потому что его можно сжать.

## Профиль CPU — отрицательный для скорости в данной реализации

Float64 NumPy, 4096×64 synthetic batch, single declared BLAS thread, 35 repeats warmup2 alternating order; параллельные настоящие SNN owners работают, timing latency illustrative; no native energy/tick claim. Первоначальный профиль имел finite input guard в compact, но не dense; сохранён initial raw/profile для прозрачности. Corrected profile все пути одинаково проверяют input shape/finite один раз:

- Adaptive guarded dense median1.685ms, factor L/R2.957ms, shared skew basis3.451ms.
- Deranged guarded dense1.806ms, L/R3.570ms, skew3.497ms.
- Fixed guarded dense1.488ms, signed-pair only1.551ms (p10/p90 overlap); no proven gain in this measured workflow.

Compact выигрывает память, а не скорость в текущем dense-optimized backend. Для production/native path at64D лучше dense if adaptive ever qualified (or compiled sparse operation plus measured profiling before activation), and fixed signed pair for persistent representation. Не обещать energy saving. Keep both storage/runtime constructions; no default/main changes.
