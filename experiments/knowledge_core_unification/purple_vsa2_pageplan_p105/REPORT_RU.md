# P105 — компактное общее восстановление страницы M

У HKB-04 `ReadPlan` хранит плотный dual на каждый адрес. Если читать все
адреса shared superposition, суммарный кэш пропорционален D×N, где N —
число активных координат нескольких записей. P105 использует один
Cholesky фактор матрицы Gram AᵀA для страницы. A — реальные связанные
подпространства HKB, не упрощённые искусственные матрицы. Вместо
хранения A или D×N dual, `Aᵀs` вычисляется по детерминированным
sign bindings и FWHT фактического Walsh-Hadamard basis HKB.
Lower triangle packed (N(N+1)/2 чисел); два triangular solve
восстанавливают все активные координаты, затем обратный FWHT проверяет
полный остаток и каждую triad/ordinal. Кэш содержит layout, не содержимое
знания, не target, не фактическую власть. Сохраняет digest guard P101/P104,
проверяет эпоху до/после вычисления. При изменении значения M при прежнем
layout используется тот же PagePlan; изменённая структура отказывается.

Подход мотивирован разделением ширины вектора и организации объёма
знания в [On separating long- and short-term memories
in hyperdimensional computing (2022)](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.867568/full);
само факторизованное чтение является независимым инженерным вариантом,
не утверждением о биологической эквивалентности.

## Сопоставление на равных данных

Три seed 9791,9793,9803, 18 страниц в реальных detached HKB worlds,
4/8/12 адресов на 256D, 4/12/24 на 512D. Один BLAS поток, 12
повторов каждой steady операции, медианы по трём seed.
Каждая страница сравнивается с полным SVD и всеми per-address
ReadPlan P104. Макс. ошибка любых значений 1.02e-14.

| D / адресов | все dense plans, B | общий factor, B | bulk SVD, ms | dense bulk, ms | factor SciPy, ms |
|---|---:|---:|---:|---:|---:|
| 256 / 4 | 131812 | 16778 | 1.185 | .429 | .595 |
| 256 / 8 | 263624 | 66187 | 3.271 | .899 | .995 |
| 256 / 12 | 395438 | 148363 | 6.064 | 1.432 | 1.600 |
| 512 / 4 | 262884 | 16778 | 1.517 | .545 | .636 |
| 512 / 12 | 788654 | 148363 | 8.647 | 1.848 | 1.622 |
| 512 / 24 | 1577318 | 591499 | 29.991 | 4.098 | 3.585 |

512D, 24 адреса: -62.5% derived-cache bytes; compile 172.65 -> 29.30
мс (5.89x); bulk ~1.14× быстрее всех dense plans и ~8.37× быстрее SVD.
Без SciPy pure NumPy fallback 6.225 мс на той же панели: экономит
байты, но медленнее всех dense plans. На малых страницах SciPy factor
также проигрывает dense bulk, хотя заметно дешевле по памяти.
Для одного hot address сохраняем прежний compact per-address plan
(0.10–0.15 мс): shared page reconstruction лишняя.
Это **политика выбора пути по числу читаемых адресов и доступному
derived-cache budget**, не активация в native readout. Сама M,
receipt directory, factual ledger и active process memory не сжаты.
SciPy необязателен; default NumPy, никакого нового обязательного
зависимого runtime.

3/3 методов тестирования: проверка точного FWHT RHS и полной
реконструкции обеих ширин; нормальное обновление M при неизменном
layout; corrupt factor и изменённый layout отказаны; вмешательство
в эпоху непосредственно во время triangular solve возвращает stale,
без результатов. Энергетических или физических
измерений не заявляются: CPU timing only.

```bash
export OPENBLAS_NUM_THREADS=1
python -m unittest -v experiments.knowledge_core_unification.purple_vsa2_pageplan_p105.test_pageplan
python -m experiments.knowledge_core_unification.purple_vsa2_pageplan_p105.benchmark
```

Использовать opt-in на page bulk path только после независимой
проверки текущего HKB donor. main/physiology/decoder/MESH unchanged.
