# P107 — точное геометрическое адресование с факторным отсевом

Wave15A content_bound уже использует нижнюю границу отсутствующих
микрозон для отсева страниц. Когда маски одинаковы, эта граница
нулевая и SVD приходится считать для всех страниц. P107 добавляет
второй **сертифицируемый** screen из P105: compact Cholesky + actual
HKB Walsh-Hadamard, без хранения распакованных значений.
Результат по-прежнему формируется только из точных SVD страниц, которые
могут войти в top-k или изменить множество ничьих. Никаких
приблизительных Hit в результатах, скрытых identity, отдельной
таблицы ответов или фактической власти.

Оценка ошибки в score: обе реконструкции имеют остаток ≤TOL,
нормированные столбцы и σ_max/σ_min≤LIMIT=32. Значит
||x_factor−x_SVD||₂≤2√D·TOL·LIMIT. Clipping/нормализация simplex
и Lipschitz геометрического расстояния дают консервативную
границу из score_error(D): 7.095e−5 на 256 и 1.004e−4 на 512.
Ordinal округление одинаково в пределах принятого допуска.
Если минимальный score_factor−bound страницы строго выше
текущего exact top-k threshold и margin ничьих, SVD всей страницы
не нужен. Иначе полный SVD: финальные hits и scores остаются
побитово теми же, что в базовом Wave15A. Испорченный/отсутствующий
опциональный factor не может сертифицировать отсев, переходим на
полный SVD текущей memory. Metadata veto, stale, budget сохранены.

## Измерения

Три seed 9841/9851/9863, 12 actual detached HKB worlds по 192/384
слотов, 16 страниц; искусственные независимые свидетельства. 96
запросов top-k 1/4 с точно совпадающими итогами bounded_search
за исключением числа выполненных SVD. Три метода unit tests:
полные policy controls, masked/soft cue, duplicate tie, corrupt
factor fallback, stale generation, граница min_margin/max_score
±1e−12. Результаты всех 96 сравнений совпали.

| D / маски | base exact pages → factor exact pages, 24 queries | Wave15A → P107, median ms |
|---|---:|---:|
| 256 / mixed | 202 → 90 | 41.88 → 43.37 |
| 256 / same | 384 → 149 | 103.29 → 75.99 |
| 512 / mixed | 237 → 110 | 261.47 → 204.33 |
| 512 / same | 384 → 174 | 509.05 → 309.96 |

Всего 1207→523 точных SVD (−56.7%); 1111 factor reads, 684
геометрически отсеянных страниц. Измерено с optional SciPy,
single BLAS thread, медиана по seed. 512D dense ~1.64× быстрее
уже оптимизированного Wave15A; 256D mixed немного медленнее.
Дополнительный derived-cache (не память M) 2.37 MB на 256 и
9.47 MB на 512, build ~86–96 ms / 516–524 ms.
При частых одноразовых поисках и малом cache budget нет основания
разрешать этот путь. На плотном стабильном M с повторными поисками
опция оправдана; factor index переиспользует неизменённые layouts.

```bash
export OPENBLAS_NUM_THREADS=1
python -m unittest -v experiments.knowledge_core_unification.purple_vsa2_factor_search_p107.test_factor_search
python -m experiments.knowledge_core_unification.purple_vsa2_factor_search_p107.benchmark
```

No native runtime activation; геометрическая кандидатная навигация,
не факт, не новый reader в MESH и не заявление о преимуществе
гиперкомпьютинга над равнобюджетной flat storage.
