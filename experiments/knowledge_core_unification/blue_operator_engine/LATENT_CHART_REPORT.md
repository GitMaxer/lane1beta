# BLUE — Shared Latent Operator Chart: скрытая разреженная геометрия

## Идея и контракт

Системы знаний могут иметь общий локальный операторный базис, не совпадающий с видимыми координатами h. Если A_j = Q B_j Qᴴ, где Q неизвестен, а все B_j имеют один и тот же разреженный блочный носитель, то отдельный A_j в исходных координатах плотный. Восстановление общего Q из независимых наблюдений уменьшает число параметров на каждый следующий оператор и позволяет компоновать локальные B_j без промежуточного переписывания h.

Кандидат latent_chart.py сохраняет ровно 32 комплексные (64 вещественные) координаты. Вектор переводится в локальный chart как xQ, затем операции B_j выполняются в нем; только на выходе x'Qᴴ. Q и каждый B_j унитарны, поэтому непрерывная геометрия и inverse сохраняются. Операторный chart не равен доказанной семантике или реальным биологическим микрозонам; это отдельный обучаемый geometric hypothesis. Матрица Q может смешивать видимые координаты всех ролей: этот тест не подтверждает сохранность конкретного raw role-slot. Сохраняется полный Gram и исходный h не мутируется.

## Два способа обнаружить топологию

1. **Spectral v1.** Каждая наблюдаемая FIT пара X_j→Y_j дает плотный unitary Procrustes A_j: SVD(XᴴY)=UΣVᴴ, A=UVᴴ. Генерируем независимые детерминированные линейные комбинации Hermitian частей A_j. Собственные вектора общей Hermitian матрицы при точной общей декомпозиции лежат в локальных блоках (с точностью до перестановки и вращения внутри блока). В полученном базисе строим graph cross-operator energy и greedy disjoint pairing. Выбираем минимальную FIT offblock leakage, независимый CAL проверяет прогноз.
2. **Commutant v2.** Одного близкого спектрального пересечения при шуме недостаточно: близкие eigenvalues смешивают subspaces. Решаем приближенный общий коммутант. Для row-major vec(P), Ad_U(P)=UPUᴴ, матрица Ad_U=U ⊗ U*. Laplacian L=Σ(2I−Ad_U−Ad_Uᴴ) положительно полуопределен. При общей generic 2D неприводимой алгебре ее n/2 проекторов образуют low-spectrum. Из оцененных (по FIT) low eigenvectors строим несколько произвольных Hermitian комбинаций, eigenbasis каждой оцениваем тем же graph pairing; hybrid выбирает лучшую FIT leakage из spectral и commutant. Не задаются скрытые Q, правильные пары или истинные outputs HELD. Число pair-blocks в данной гипотезе фиксировано, не универсальная оценка истинной размерности. Плотная матрица L=(32²)×(32²) и eigensolve стоят порядка 16 MiB матрицы плюс временные массивы (например один Kronecker ещё 16 MiB) на обучение. Не утверждается, что это желательно для каждого тика или для 256/512 complex координат: там необходима матрично-свободная реализация.

CAL отвергает высокую ошибку локальных прогнозов >.35 и отсутствие преимущества над same-chart diagonal fit. В v1 обнаружена скрытая ошибка: noise-induced commutator между независимо оцененными A_j может выглядеть ненулевым, даже если исходные операторы строго коммутируют. Поэтому v2 дополнительно вычисляет **независимый** плотный набор Procrustes на CAL и проверяет согласованность направления коммутаторов FIT и CAL: normalized cross energy> .02², alignment≥.20. CAL матрицы не участвуют в выборе Q или topology и не переписывают FIT coefficients. Это консервативная evidence эвристика, не формальный confidence level. Нужен full-rank CAL. Высокая оценка одного коммутатора без независимого подтверждения недостаточна.

## Основной эксперимент

8 seed: 12809,12821,12823,12829,12841,12853,12889,12893. Семь семейств скрытых законов, пять уровней независимого комплексного шума наблюдения, 280 условий. 4 отдельных оператора, 64 FIT / 32 CAL / 128 HELD источников. Прямые одиночные переходы наблюдаются; пути (0,1), (1,0), (0,2,1) и (3,1,2,0) никогда не предъявляются при FIT/CAL. Cleanup — известный искусственный словарь, не генерация. Projector overlap измеряется против истинного Q исключительно **после** получения кандидата: assignment по Frobenius overlap, не используется как сигнал обучения. Из-за gauge не сравниваются фазы/координаты Q напрямую.

### Сильный общий скрытый 2D chart

| Шум FIT/CAL | v1 спектральный, coverage / relative path error | v2 hybrid, coverage / relative path error | global-dense Procrustes error | ex-post projector overlap v2 |
|---:|---|---|---:|---:|
| 0 | 8/8 / ~0 | 8/8 / 1.74e−14 | 2.86e−15 | 1.000000 |
| .05 | 8/8 / .19810 | 8/8 / .01912 | .04830 | .999880 |
| .15 | 0/8 / refused | 8/8 / .06063 | .14522 | .998673 |
| .25 | 0/8 / refused | 8/8 / .10860 | .24053 | .995379 |
| .50 | 0/8 / refused | 0/8 / refused | refused | — |

При каждом σ≤.25 v2 дает 4096/4096 HELD cleanup и 2048/2048 true AB/BA order. Raw monomial и raw pairs_witnessed не смогли квалифицировать общий банк ни на одном из этих условий: правильные локальные пространства не совпадают с raw slots. Плотный baseline также получает 4096/4096 cleanup и 2048/2048 порядок при σ≤.25; преимущество v2 — ниже аналоговая ошибка и меньшая банковская стоимость, не уникальное распознавание словаря. Hybrid выбирает commutant у всех 24 шумных qualified seed×noise. Уровень .25: 1.72% FIT matrix offblock energy в среднем, direct/CAL guards пройдены, mean projector overlap .995379. Данные не дают доказательства полноценного нативного знания. Чистое восстановление хуже точного global-dense лишь в пределах округления eigensolve и gauge (1.74e−14 vs 2.86e−15). Worst-case qualified inverse error ≤2.95e−15, Gram drift ≤2.92e−15 на strong-law. Медианное время acquisition с commutant ~.28 s на одном CPU, а не физический тик.

### Отрицательные и опасные случаи

- Strictly commuting hidden bank: v1 ошибочно accepted 8/8 при σ=.15 и возвращал формально noncommutative chart, хотя истинный AB и BA совпадают. Даже perfect known dictionary cleanup 4096/4096 не разоблачал проблему. v2 после independent commutator witness отверг все 40/40 условий на том же panel (noise0 — commutative_refused; noisy — witness_refused), плюс 48/48 на новых seed дополнительного weak/noise panel. Это подтверждает конкретную защиту на данных, не универсальную статистическую гарантию.
- Independent unrelated pair charts, dense global laws, common 4D blocks (неподходящая 2D гипотеза), банк с одним outlier operator: v2 0/40 accepted для каждого типа. Dense Procrustes остаётся сильным контрольным решением при σ≤.25. Нельзя считать все плотные поля скрыто pair-образными без evidence.
- Weak shared pairs: fixed minimum pair energy .01 слишком строг для малых углов .025–.075. v2 clean 3/8, noisy .05 1/8; .15/.25/.5 abstain вместо искусственного order. В свежей абляции предустановлен lower energy threshold .001 с тем же independent commutator witness. Отдельные seed 13063,13093,13103,13109,13121,13127,13147,13151: clean 8/8 при 64/32 и 256/128; σ=.05 7/8 при 64/32 и 8/8 при 256/128, mean paths .01895/.00863; σ=.15 при 64/32 0/8, при 256/128 3/8, error .02627. Каждый qualified weak condition дает все256 order cases/seed. Случайные commuting controls 0/48 false accepts. То есть слабая геометрия требует подтверждения более мощной выборкой; не автоматически снизить порог для всех режимов. Целевой energy threshold — исследовательский параметр, default остаётся .01.

### Масштаб количества операторов и выборки

Независимые от основного panel 4 seed 12901,12907,12911,12917. 96 условий strong shared law: bank 2/4/8/16, FIT64/CAL32 и FIT256/CAL128, noise .05/.15/.25. Сохранены spectral-v1 и hybrid-v2 receipts. 96/96 квалификация у v2. На 8-step невиданном пути:

| Bank count | σ=.25, FIT64 error | σ=.25, FIT256 error | FIT256 mean projector overlap |
|---:|---:|---:|---:|
| 2 | .2142 | .0853 | .998268 |
| 4 | .1457 | .0588 | .999382 |
| 8 | .1178 | .0467 | .999714 |
| 16 | .1101 | .0473 | .999868 |

Увеличение числа независимых операторов может уточнить общие пространства: не каждое знание требует новую карту. Дополнительные наблюдения и хранение не бесплатны; comparison uses independently generated worlds per bank size, не one-world monotonic causal scaling. Сильные контрольные dense также хорошо квалифицируются на основном panel.

## Реальная стоимость общего chart

Shared Q complex128 16 384 B; каждый pair local operator 1280 B including actual coordinate arrays; dense global 16 384 B/operator без Python overhead. M=2: 18 944 vs 32 768 (−42.2%); M=4: 21 504 vs 65 536 (−67.2%); M=8: 26 624 vs 131 072 (−79.7%); M=16: 36 864 vs 262 144 (−85.9%). Один оператор chart дороже dense; общий bank начинает экономить от двух. Full transform Q и Qᴴ стоят 2048 комплексных продуктов на путь; затем 64/step vs visible dense1024/step. При последовательном исполнении арифметический break-even k≥3, но **не** CPU latency. Нативного состояния, постоянно живущего в chart, не предполагалось.

Кроме последовательных шагов реализован exact local path fusion: раз все B_j имеют общие непересекающиеся блоки 2D, композиция снова состоит из этих же блоков. Такой путь можно сформировать динамически (128 complex products на каждое дополнительное 2×2 block matrix multiplication по всему 32D chart), затем один локальный векторный проход и Q/Qᴴ при boundary. Cached path хранит 1024 B чисел vs dense fused 16 384 B, не копирует Q. Внутренние координаты канонически группируются подряд, чтобы убрать gather/scatter из fused path. Независимые 8 seed 13001,13003,13007,13009,13033,13037,13043,13049, банк8, σ=.15; все модели квалифицированы. Exact parity sequential, cold local fusion, compiled chart, equivalent dense fusion проверена на 56 длинах/seed-сочетаниях (128 HELD rows per condition), max relative error 2.34e−14.

| path length | chart sequential single µs | chart cold fused single µs | dense sequential single µs | dense cold fused single µs | chart compiled µs | dense compiled µs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.47 | 7.09 | 1.01 | 1.35 | 6.43 | .92 |
| 2 | 14.03 | 8.57 | 1.83 | 5.84 | 6.39 | .93 |
| 3 | 18.60 | 9.97 | 2.67 | 10.20 | 6.42 | .92 |
| 4 | 22.78 | 11.23 | 3.44 | 14.39 | 6.32 | .93 |
| 8 | 40.70 | 16.92 | 6.65 | 31.73 | 6.28 | .92 |
| 16 | 76.10 | 27.88 | 13.08 | 65.67 | 6.27 | .91 |
| 32 | 148.26 | 50.43 | 25.73 | 135.27 | 6.27 | .91 |

Cold fusion local побеждает **cold density matrix fusion** примерно от k=4; но CPU dense sequential direct остается быстрее, если требуется всего одна строка, а pre-fused dense cached еще быстрее. Batch128 cold fused local медленнее dense (на k=32 ~191 vs148 µs). Приоритет chart — компактный reversible bank, shared latent structure и уменьшение статистической ошибки при ограниченных наблюдениях. Arithmetic FLOPs not equivalent to CPU time; любая реальная spiking cost должна измеряться в организме. Ускорение относительно dense fusion одного пути не означает общий выигрыш над оптимальным dense алгоритмом. Никаких GPU/Loihi/physical tick заявлений.

## Воспроизводимость

8/8 регрессий: exact hidden chart, inverse+Gram, 64D packed real, path fusion, dense/unrelated/commuting refusal, noisy commutation witness, source overlap/rank, corrupt CAL.

Из корня репозитория (BLAS и OMP 1):

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.blue_operator_engine.test_latent_chart -v
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_latent_chart
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_latent_chart --scale --seeds 12901 12907 12911 12917 --output experiments/knowledge_core_unification/blue_operator_engine/latent_chart_evidence_scale.json
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_latent_chart --fused --seeds 13001 13003 13007 13009 13033 13037 13043 13049 --output experiments/knowledge_core_unification/blue_operator_engine/latent_chart_evidence_fused.json
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_latent_chart --weak --seeds 13063 13093 13103 13109 13121 13127 13147 13151 --output experiments/knowledge_core_unification/blue_operator_engine/latent_chart_evidence_weak.json

Historical v1 spectral negative evidence: run same base/scale with --legacy-spectral (only diagnostic mode with intentionally removed independent commutator witness; do not adopt to runtime). Full per-seed receipts are compressed losslessly xz, including spectral v1 and scale v1, v2 base, scale, weak and fused. Next physical gate: learn operator pairs from genuinely observed HKB/Cortex state transitions, verify shared-chart geometry does not destroy role/identity provenance, use independent recurrent outcomes rather than target answers, and match native compute costs. A chart discovered from synthetic unitary laws alone is not qualified to replace HKB or native encoder.
