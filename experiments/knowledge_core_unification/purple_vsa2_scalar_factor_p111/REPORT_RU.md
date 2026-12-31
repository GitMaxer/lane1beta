# P111 — заключительное matched сравнение Wave15B scalar vs Purple P107 factor

P107 был хорошим кандидатом против Wave15A mask-only search; в течение
часа SYNARCH опубликовал более компактный Wave15B scalar-bound.
Не оставлять параллельный слой просто потому, что он прошёл тест:
сравнить обе реализации на тех же exact HKB pages и запросах.

Два свежих seed 9847/9857 × две ширины 256/512 × mixed / same mask,
192/384 объектов, 16 страниц, 4 одинаковых запроса top-k1/4 на мир,
32/32 exact status, candidate, hits, scores, tie parity (только
число точных SVD разное). Pure NumPy base+scalar, SciPy optional
factor (то есть не ослабляли P107). One BLAS thread.

| D/masks | mask-only ms | Wave15B scalar ms | P107 factor ms | SVD pages base/scalar/factor |
|---|---:|---:|---:|---:|
| 256 mixed | 56.56 | 28.58 | 47.41 | 64/17/23 |
| 256 same | 119.19 | 47.15 | 79.10 | 128/22/42 |
| 512 mixed | 182.02 | 107.77 | 138.56 | 59/20/30 |
| 512 same | 541.84 | 178.04 | 355.00 | 128/21/55 |

Scalar 4/4 быстрее, при 16 pages 1 152 bytes scalar values +
layout pins (не полный Python object), P107 packed factors
2 374 832 / 9 465 008 bytes. Скалярный метод также выполняет
меньше точных SVD. **Предпочитать Wave15B scalar для content
search. P107 не интегрировать в общий путь**, оставить
воспроизводимый эксперимент. P105 shared bulk inverse остаётся
отдельным opt-in для задачи восстановления всех адресов страницы,
не для поиска. Никаких изменений defaults или main.

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.purple_vsa2_scalar_factor_p111.compare
```

Wave15C также импортирован в Purple: 22/22 changed paths exact,
0 удалённых путей, production runtime/training совпадают с main.
6/6 локальных detached tests Wave15C. В его upstream-отчёте
зафиксированы реальные физические 2120 тиков восьми малых owners,
но специфический выигрыш bound over sham при gain0.75
не повторился (Mesh9/12 и 9/12). Это чужой upstream результат,
не новые native тики Purple. Никакой активации gain.
