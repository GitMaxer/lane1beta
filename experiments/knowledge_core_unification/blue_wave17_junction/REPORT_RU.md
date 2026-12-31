# Wave17B — адаптивная перекрывающаяся геометрия знаний

**База** exact shared Wave16 `635879821aae99caf09a74582ff2cbde66fcccaf` и Blue Wave17A `45249ff351a61a07174d6870b659c32e1c723853`. One HKB/ExperienceCore owner, источник/роль/scope current; только совместно подтверждённые source observations и независимые FIT/CAL/HELD source groups. Research-only, no native activation.

## Что реализовано

Дизъюнктные блоки Wave17A не представляют перекрывающуюся зависимость A-B-C и B-C-D одновременно. Новый learned decomposable junction forest допускает общие оси: условный фактор P(new|separator), сепаратор принадлежит ранее существующей клике и не учитывается повторно. Структура приобретается из FIT через penalized likelihood (BIC), multi-start greedy; независимый CAL сравнивает independent/disjoint/junction/full dense. Нормализация из общей согласованной Dirichlet-mass, точное вычисление marginal/conditional через variable elimination с минимальным induced width, не обязательная плотная 3^D структура. Unknown support отказывает; output inference, не факт. Forged plan и stale/wrong scope/refusal тестируются. Динамика с перекрытием здесь не универсальный граф: running-intersection forest ограничен, categorical only.

Также разработан точный FIT-only DP (состояние: seen vertices, доступные separators); для 6 осей/клик до3 он посещает 19,920 состояний, предотвращает повторный поиск эквивалентной структуры. При превышении заданного cap — явный отказ. На 3 свежих seed **не дал прироста над гораздо более быстрым greedy** на данных закономерностях; сохраняем как bounded reference, не включаем default.

## 36 независимых source panels, 9 seed, 22464 фактических HKB observations, 3456 held predictions

Каждый panel144 FIT+72 CAL+96 HELD entities с двумя независимыми witness groups. 1/2/3 случайно скрытых фасета, joint exact unique-argmax, отказ и NLL с равномерным penalty. Три независимые серии: strict CAL 11311/11317/11321; свежий CAL allowance .01 11329/11351/11353; exact search 11369/11383/11393. По 4 controlled world types. FIT-only structure, нулевая информация об ответах held при выборе.

- **Шумное перекрытие (12% в каждом условном шаге):** junction 647/864 unique-correct,29 отказов, NLL831.72; dense594/864,101 отказ, NLL1215.49 (−31.6% joint NLL при меньшем отказе); disjoint существенно хуже. CAL выбрал junction/DP в8/9 noisy panels (один disjoint сохранён: не ретроспективно выбираем held winner). Typical 80 parameters vs 728 dense; intermediate factor tensors max27 vs729 full dense (включая факт создания условной таблицы до slice). С полным output на все шесть осей неизбежен729-cell output; реальный total M+metadata storage gain не заявлен.
- **Детерминированная перекрывающаяся зависимость:** junction и dense оба864/864, но dense выигрывает proper score. CAL выбирает dense в9/9. Junction56 vs728 parameters; strong sparse exact dense counts остаётся конкурентным (в детерминированном мире малое число ненулевых cells). Не заменять dense ради структурной элегантности.
- **Раздельные тройки:** junction эквивалентен disjoint на held; no additional benefit. Null — в9/9 independent выбран, no fabricated dependencies.
- **Точный DP:** 3 свежих seed ×4, held junction_exact = greedy во всех12 панелях по accuracy/refusal/NLL (погрешности FP64); bounded exact verification полезна, но не ускорение и не лучший default. 

Первая инженерная версия счётчика peak считала только после slice и недооценивала dense. Исправлено: сохранены финальные результаты повторного прогона с полными factor tables, не выдаём раннюю оценку за benchmark. Тесты: 5/5, в том числе exact variable elimination vs full probability tensor, normalization, running-intersection, input/forgery/cap. CPU actual HKB, не нативный SNN. В следующих этапах: dynamic witnessed separators under revisions, sparse factor contraction, calibration/noise source shift; only qualified native transport with matched Gram; main/shared/default untouched.

```bash
python -m unittest experiments.knowledge_core_unification.blue_wave17_junction.test_junction -v
python -m experiments.knowledge_core_unification.blue_wave17_junction.benchmark --out /tmp/greedy.json
python -m experiments.knowledge_core_unification.blue_wave17_junction.benchmark --fresh --out /tmp/fresh.json
python -m experiments.knowledge_core_unification.blue_wave17_junction.benchmark --exact --out /tmp/exact.json
```
