# P106 — совместное вычисление альтернатив внутри общей генерации Wave15A

Синхронизация с `multidimensional` 85c89ffaa4e5ab9a5a87ce99d39e29b1ee55727c:
новые 60 путей Wave15A сохранены точными; 524 пути, изменённые или
добавленные Purple независимо от Wave14, сохранены из Purple (плюс
совместимые P106-адаптации). Три общих файла `hkb/readplan.py`,
`hkb/trajectory.py`, `global_merge/unified_read.py` взяты из Wave15A:
она независимо усилила compile-only seal, binding calibration
owner/epoch, проверку M против текущего witnessed field и private pinned
read. Это сильнее частично пересекающегося P104. Сохранена P101
защита полного `Memory.refresh` от повторного использования повреждённой
страницы: Wave15A RevisionMemory отдельно может корректно перестроить
чистую M из фактов. Исторические P104 до/после и отчёты оставлены
в исходных коммитах; адаптированы тесты под Wave15A status semantics
(interference/stale вместо invalid_plan/invalid_theta).

## Новая функциональность

Wave15A `ExperienceCore` уже соединяет source-qualified chart и HKB
в одной атомарно опубликованной generation. Однако её обычный reader
по-прежнему не вычислял `hkb.alternatives.v1` trajectory. P106
использует ровно эту общую M, её внутренний owner, private cached
snapshot, фактическое свидетельство и frozen Program. Никакого
третьего хранилища. Разные коррелированные варианты проходят
вычисление P101 по отдельности, затем возвращаются как branch-indexed
результат, не усредняются до применения закона. Обёртка оставляет
обычный Wave15A read неизменным, запрещает неправомерную promotion
навигации, проверяет владелец/предикаты/ширина/seed кэша и generation CAS.
Wrong scope, stale chart witness, uncertain/неполные данные не создают
траекторию. Факт остаётся отдельной линией. execution_permitted=false.

## Результаты замороженного joint state

Три свежих seed 9811/9821/9833 × 256/512 = шесть синтетических
циклов на actual ExperienceCore API, не нативная генерация:
- До приобретения chart 6/6 unknown navigation при observed facts.
  После общей source-qualified acquisition 6/6 trajectories.
- На 6/6 совпали независимый генератор закона, по-веточное действительное
  travel и пакетный transport. Два различимых связанных мира при
  совершенно равных маргиналях сохранены; 12 правильных ветвей
  основного варианта плюс 12 ветвей встречного разбиения.
- Поэтапная ревизия M: начальный конфликт и затем несовместимая
  ветвь отказаны 12/12 без перераспределения массы. Frozen snapshot
  6/6 прежний, Θ digest 6/6 прежний; protected old content 6/6
  неизменно в 1e-10. Scope/revoked-source controls сохраняют факт,
  но не вычисляют траекторию. Вмешательство в shared owner
  непосредственно во время активного вычисления целиком отказывается.
- Дополнительная проверка существенна: новая upstream Wave15A
  `travel` проверяет восстановленное M против текущей witness lane,
  но прежний Purple batched path не имел этого gate. При контролируемой
  абляции только witness comparison, coherent altered M с
  пересчитанным digest даёт 6/6 ложных inferred_alternatives;
  max ошибка маргинали 0.16428571428572 при observed fact.
  В обновлённом P101 batch и reference: 6/6 отказа, нет содержимого
  ни одной успешной ветви. Проверка не подменяет M значениями факта;
  это защитное сравнение, не ещё один storage механизм.

## Проверки

```bash
export OPENBLAS_NUM_THREADS=1
python -m unittest -v experiments.knowledge_core_unification.purple_vsa2_experience_joint_p106.test_experience_joint
python -m experiments.knowledge_core_unification.purple_vsa2_experience_joint_p106.repro_ablation
python experiments/knowledge_core_unification/global_merge/wave14_smoke.py
python experiments/knowledge_core_unification/global_merge/wave15_smoke.py
```

Wave14 239/239, Wave15A 39/39, Purple P101–P106 23/23 test
methods (часть гейтов включает несколько seeds и ширин).
Реальные causal paths Wave15A+P101 здесь выполняются на искусственных
source-qualified views. Нет нового живого обучения/спайков,
физиологических или MESH измерений, доказательства преимуществ
геометрии над равнобюджетной flat моделью. Main не изменён.
