# Wave17C — перенос приобретённой совместной геометрии по траектории

**Идея:** одна обученная Θ содержит нативно определённые HKB relation laws (не supplied correct branches); источник M содержит фактически приобретённые совместные conditional factors. Композиция закона на атомах перемещает оси и их категории, не сводя joint distribution к маргиналям. Прямой механизм: terminal cue → inverse path → переменные исходного junction forest → exact contraction → pushforward target axes. Без полного 3^D представления, промежуточного выбора категории/токена и нового owner. Квалификация compile повторно вычисляет `freeze` по текущим relation sources, сравнивает байты: просто публичный dataclass replace+rehash не может подменить закон. Test показал, что generic Program.current у подменённого закона мог оставаться True, но наш compile его отвергает; это локальное усиление boundary, не утверждение исправления всей shared системы. Revocation/forged path/stale owner блокируют. Отдельно проверена реальная перестановка по ground-truth fixture map в независимом тесте, AB≠BA. Никаких default/native изменений.

## Exact path test (3 свежих seed11423/11437/11443)

576 terminal conditional requests на четырёх упорядоченных путях, каждая source state получена из независимого HKB held. 543/543 принятых совпадают с сильным dense transformation,33/33 одинаковый отказ, max error4.45e−16. 1–3 неизвестных target axes, source qualification не подставляет ответ. Numeric factors864–888B vs dense cache5832B на один path (23328B на4), plan mapping488B. Полный storage owner/journal не уменьшается этими цифрами. Одно чтение direct factor медленнее dense cache (.77–.87ms против .21–.23ms), decline as default small-size speed optimization. Compile отдельное ~10ms rederive. Для большей D и sparse scopes важна bounds/peak (27 cells в этих чтениях), не обещание общего ускорения.

## Batch exact trajectory, 3 независимых свежих seed11471/11483/11489

192 requests/panel × 4 repeats, 48/48/47 unique underlying queries: при разном порядке/путях один и тот же оригинальный условный запрос можно вычислить ровно один раз из той же M. Новый bounded batch upfront проверяет issued plan и source generation, конвертирует ordered targets; вычисляет и кеширует только временные исходные contraction, возвращает независимые outputs; aggregate tensor budget; никакого частичного результата при forged subrequest. 564/564 принятых и12/12 отказов совпадают со scalar и двумя dense контролями на всех повторениях; max FP64 error5.56e−16.

| median ms /192 | seed11471 | 11483 | 11489 |
|--|--:|--:|--:|
| scalar |164.40|164.02|148.04|
| factor batch |4.58|4.10|3.81|
| dense cached scalar |43.88|45.34|38.85|
| **dense batched + same dedup** |3.01|4.09|2.88|

**Важный отрицательный контроль:** 36–40× vs scalar, но strong equal-batch dense быстрее/сопоставима. Не называть чистым gain над dense. Factor representation хранит 720–936B numeric count vs5832B dense source cache, т.е. возможный tradeoff RAM/large sparse path; полную стоимость данных, индексов, revocation и многоуровневых факторов нужно проверять отдельно. Exact path + batch — полезные компоненты единого source-bound API; no promotion до независимых native/large scale results.

`path.py`/`batch.py`, 3 path tests +2 additional batch tests PASS (batch unittest также повторяет 3 path tests). `path_results.json`, `batch_results.json`. Source pinned Wave16, Blue17B `01c769f4602989e54401293298bf0f82c3ede5c3`.

```bash
python -m unittest experiments.knowledge_core_unification.blue_wave17_junction.test_path experiments.knowledge_core_unification.blue_wave17_junction.test_batch -v
python -m experiments.knowledge_core_unification.blue_wave17_junction.path_benchmark --out /tmp/path.json
python -m experiments.knowledge_core_unification.blue_wave17_junction.batch_benchmark --out /tmp/batch.json
```
