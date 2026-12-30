# Blue HMCE Engineering V2 — context-local bridge charts и жизненный цикл

Отдельное расширение к замороженному `typed_geometry.py`; V1 SHA не изменён. `context_chart.py` реализует контекстные маршруты из точных literal context spans, а не внешнего правильного ответа. Фит локальной карты исключает сам постоянный context coordinate (чтобы не пройти CAL за счёт тривиального восстановления route marker). Центрирование в cross-prediction вычисляется только на FIT, постоянные признаки исключаются из admission; на CAL требуется и относительное преимущество над shared fallback, и абсолютный центрированный остаток ≤.8. Новая topology допускается/заменяется только после двух независимых source windows с той же topology. Два независимых неудачных окна retire, первая неудача оставляет прежнюю карту явно как hysteresis. Ревизия или отзыв фактического поддерживающего источника немедленно quarantines соответствующий маршрут; source_id/revision нельзя использовать как повторное независимое окно, FIT/CAL разделены. Unseen context — точный stock native query (default abstain), known underqualified context — явно shared fallback; stale context — stock until re-admitted. Нет изменения main/runtime, независимого знания роли не утверждаем.

Fixed global/shared/local parameter reservations; активное deployment-сравнение считает весь shared + все активные local карты. Локальная карта другого context не refit при изменении соседа, фиксированная квота не перераспределяется. Экспорт exact chart snapshot/FP64 hash, source support revision и route lifecycle metadata. Отдельно actual active FP64 storage и все экспериментальные dense/sham контрольные матрицы; logical raw bytes не Python RSS.

## Проверки

```bash
cd experiments/knowledge_core_unification/blue_hmce_engineering
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_context_chart.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 stress_context.py --out context_stress_result_new.json
```

**11/11 V2 invariant tests PASS** (5.493s). Initial preflight 9/11: относительная CAL квалификация позволила случайный refit на random law; новый topology, которую shared лучше уже объяснял, не должен считаться local gain. Усилен absolute+centered CAL gate, исправлена контрольная тестовая постановка; initial failure log сохранён. Затем prereg frozen before fresh stress (seeds3607/3613/3623), 6 seed/world, 48 windows (structured и random), 2304 unique held source groups и 6912 held comparator evaluations. Фактический CPU wall proxy 30.264s. Detached source-witnessed synthetic cross-prediction, not native energy/language.

| World/context | Global held normalized error (all8 windows) | Contextual | Wrong-route sham / fallback |
|---|---:|---:|---:|
| Structured, stable c0 | .82522 | .41347 | 1.18926 |
| Structured, changing c1 | .96458 | .80011 | 1.46219 |
| Structured-active c0 (windows1,2,3,7) | .84587 | .32995 | 1.66008 |
| Structured-active c1 (windows1,2,3,7) | .84828 | .33000 | 1.65472 |
| Random c0 | 1.02229 | 1.02229 | 1.02229 |
| Random c1 | 1.01564 | 1.01564 | 1.01564 |

**Хронология:** 3/3 seeds обе карты admit на втором независимом окне, c1 refit на windows2–3 после изменения наблюдаемой зависимости (same topology), случайный c1 retained на window4 / retire на window5 / awaiting на window6 / readmit на window7. Всего structured 9 admissions,6 refits,3 retirements. **0/24 random-world windows с admission**, no active local charts. Stable c0 exact receipt 21/21, включая 18/18 later unrelated windows; raw identity preserved in all 6912 evaluations (every comparator panel checked all24 rows). Unknown context stock exact48/48. Role-context declaration only literal source. 

**Отрицательное:** hysteresis оставляет устаревшую карту на первый random-law window; changing c1 windows4–5 contextual error1.45654 vs global1.07785, то есть временно хуже. Re-admission также delayed; глобальная карта может быть предпочтительнее при неопределённости. Wrong-route sham сравним только при ≥2 active routes, иначе явно fallback. Same upper ceiling 2048 coefficients (global/shared+local), **не равная фактическая ёмкость**: peak contextual680 vs peak global280 по этим panels. Local maps дают больший активный параметрический бюджет из-за нескольких charts; нельзя объявить преимущество именно геометрии при equal actual parameter budget. Peak all experimental FP64 map bytes53504, не включает Python overhead, источник/копии sidecar и CPU/GPU/tick energy. Следующий контроль — global dense/rank под actual active local budget и native source-conditioned chronology. V2 не изменяет V1 и не активируется в runtime.
