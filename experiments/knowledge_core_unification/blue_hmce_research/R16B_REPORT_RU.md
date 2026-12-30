# R16b — source-independent предварительно вычисленный FP guard

**Итог:** устранён лишний dense per-source arithmetic в численном guard без изменения обученных моделей, геометрии, CAL threshold или held решений. Exact score parity по-прежнему только в dense verifier; новая sparse схема гарантирует проверенное решение на исходных frozen источниках, а не битово точный raw score. Арифметический выигрыш заметен, но Python microbenchmark не даёт универсального latency gain. No owner/native learning.

## Механизм и строгая проверка

Все замороженные матрицы R16/R15 точных Git-receipt archives. Каждая source-derived monomial feature явно принадлежит [−1,1] (проверены все 55,296 source views). При компиляции сохраняются только actual nonzero weight row indices, coefficients, finite source feature DAG и source-independent conservative per-row error bound `(γ_193 + γ_max_row_nonzero +2eps)*sum_abs_weights + tiny`, где `γ_n=n*eps/(1−n*eps)`. Так как |x|≤1, bound покрывает любую допустимую observed input; больше не требуется плотное вычисление `sum(abs(matrix*x))` на каждом запросе. Проверяется active feature domain перед вычислением; malformed 1.01 и NaN fixtures отказаны, без выбора результата. Unknown actual context typed storage не авторизует банк, source contradiction gate unchanged. Никакой label/held в numerical guard.

Actual sparse dot over precompiled row support. Sign, strict |score|=1e−8 и CAL confidence threshold сравниваются с precomputed bound; если возможна FP crossing, fallback exact zero-fill dense verifier. Все исходные R16 source receipts сопоставлены, повторное выполнение независимого precomputed guard даёт **46,080/46,080 exact reference decisions and authorization**; 9,216 missing actual typed context abstentions, 12,796 authorized; 911 exact dense fallbacks — столько же, сколько в первоначальном per-source bound (не увеличилось). Ни одного near strict-margin crossing, max raw arithmetic error2.66454e−15. Raw returned score bit-exact 2,156/46,080, не выдаётся за полную FP equivalence. Для exact numeric score использовать original zero-fill dense matrix arithmetic (R16 доказал46,080/46,080); sparse guard — только decision-equivalent при квалифицированном source domain.

## Реальная арифметическая цена и время

|  | fixed poly | adaptive poly | typed local selected bank |
|---|---:|---:|---:|
| Средние actual multiplications feature + active sparse score + fallback dense | 144.70 | 141.67 | 181.12 |
| Старый R16 с dense per-source bound | 1688.70 | 1685.67 | 1725.12 |
| Полная feature library232 + unguarded sparse weights80 / selected typed40 | 312 | 312 | 272 |
| Per-source dense bound multiplications, old→new | 1544→0 | 1544→0 | 1544→0 |

Typed средняя цена выше fixed/adaptive compiled из-за666/9216 numerical dense fallbacks (общее911/46080) несмотря на меньшую actual feature/weight поддержку. Учтены 1544 weight multiplications на каждый fallback; отдельно реальные active domain checks (280,704 typed,1,042,944 fixed,1,018,496 adaptive), comparisons/abs/bounds не бесплатны. Precompute row sums one-time, не per source. Это ~33% меньше arithmetic compared full library+selected typed40 (а не claim wall). Exact raw-score mode по-прежнему full dense verifier cost, нет предлагаемого изменения оригинальных FP scores.

Fair CPU fixture feature+score+numerical guard, одинаковые уже разобранные FIT source primitives, 1280 calls×3 rounds, parsing/hash excluded. Медианы full library+dense reference vs compiled sparse guard: fixed .05157s→.07205s, adaptive .05377s→.08200s (compiled Python **медленнее** несмотря на arithmetic reduction), typed .08591s→.06167s (reference rounds .04883–.10147s overlap compiled .05920–.06398s при concurrent native owner, поэтому robust wall gain не утверждается). Нужен эффективный векторизованный/нативный kernel, а не Python row loops, прежде чем рекомендовать для производительности организма. No whole native owner speed/energy claim.

## Reproduction

`precomputed_sparse_guard.py` exact frozen R15 inputs and R16 receipt alignment, actual source bounds and compiled decisions verified per source. `benchmark_r16b_fixture.py` small equal-feature+score fixture, no held tuning (FIT primitives). Exact second execution `receipts.jsonl.gz`/summary bit-identical; timing nondeterministic separately. `r16b_guard/{receipts.jsonl.gz,summary.json,TIMING.json,FAIR_TIMING.json}`, manifest. R16 original expensive guard and all original scores/decisions preserved; no model, gate or architecture changed after frozen held. No actual Flat owner started; G14 separate actual native task.
