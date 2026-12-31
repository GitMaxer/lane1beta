# P114 — independently mutable relation / filler factors на real Flat input

P113 восстанавливал новые предикаты в known voice/scope, но active/
passive делили точный predicate span. P114 проверяет более сложную
композицию: различные лексические формы одного внешне засвидетельствованного
отношения (gave ... to / received ... from; sent ... to / got ... from).
Не передаётся target answer, индекс целевой роли/объекта или
истинный relation label при чтении.

## Механизм

Фиксированная операция Θ выделяет unique observed filler span
в числовом 64D predicate view, затем по двум независимым
согласованным источникам с разными filler values сохраняет
инвариантные prefix/suffix, relation candidate и actor orientation.
Не фиксируем токен by/from/to вручную в operator. Relation M
получает новые шаблоны под CAS, независимо от filler anchors,
которые получены из отдельных actual source-view наблюдений
без rel/role label. Scope M остаётся source-qualified отдельно.
Два взаимно дополняющих **candidate indexes**, не второй
фактический HKB. При конфликте шаблонов/ролей, незнакомой
позиции, source mismatch, неверном observed scope или
отсутствии object anchor отказ. Обновление M не переписывает Θ.
Canonical role-block формируется из actual numeric input
только после согласованной candidate orientation, не фактической власти.

## Проверка

Native Flat 2×128 CPU, точный runtime SHA
87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71
(233 файла), original GPT2 assets, torch 2.9.1+cpu. Три свежих
seed 10253/10259/10271, **0 физических тиков**. Новые held имена
(включая многотокенные), observed mention spans извне.
Известные объекты a book/a card, четыре отдельно наблюдённых
новых filler spans (в том числе многотокенные);
три scope и две независимые лексические ориентации.

| Новая relation × новые fillers (288 held queries) | Верно | Отказ |
|---|---:|---:|
| Старый M | 0 | 288 |
| Только новая relation | 0 | 288 |
| Только новые filler anchors | 0 | 288 |
| Оба независимых приобретения | **288** | 0 |

Дополнительно:
- 144/144 new relation × known filler, 288/288 old relation ×
  new filler корректны. Protected old 144/144 exact outputs до/после.
- Полный набор 864/864 правильных role/filler/relation/scope
  blocks, 0 wrong. Сильный matched flat factor comparator
  864/864 exact parity. Нефакторизованный exact observed middle
  frame inventory + отдельный known scope восстанавливает только
  288/864, 576 отказов.
- 864/864 forced wrong scope и 60/60 hard unknown отказаны.
  Duplicate group alias, conflicted role/relation и revoke,
  stale CAS, single-filler nonqualification, inferred source
  — отдельные 3/3 tests. Нет native decoder activation.

**Что доказано:** независимо наблюдаемые relation и filler anchors
компонуются для новых сочетаний actual native input без заучивания
готовой траектории или target answer. Фиксированный механизм
не требует полностью известного предложения. Это не решение
автономной идентификации незнакомого слова/произвольной грамматики;
значение relation и object из явно внешне типизированных источников,
scope receipt независимый, геометрические anchors точные.
Нельзя объявлять превосходство перед равной flat факторизацией.
Следующий шаг — связать candidate typing с source-qualified
общим ExperienceCore при независимом фактическом свидетельстве,
затем проверить transfer на неавторских/новых frames.

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.purple_vsa2_open_filler_p114.test_relation
python -m experiments.knowledge_core_unification.purple_vsa2_open_filler_p114.native --assets /path/to/data_root --out /tmp/p114.json
```

Первый panel receipt и расширенная контрольная серия сохранены.
No private tensors, no main writes, no runtime changes.
