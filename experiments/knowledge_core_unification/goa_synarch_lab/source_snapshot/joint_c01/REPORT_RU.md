# GOA-Lab C01 — фактические интерфейсы Orange G32 + Yellow GY12

**Результат:** независимый detached integration fixture выполнен на
реальных запиненных файлах обоих исследовательских направлений.
Верификация выдержала пропуск endpoint и противоречия за пределами
shortlist. Но **преимущества product-геометрии над сильным flat-контролем
нет**, а в узком indexed typed query прямой Yellow/HKB значительно
дешевле предварительной геометрии. Нативного применения, общего
source binding и merge нет.

## 1. Какие реальные реализации использованы

- [Orange G32](https://github.com/GitMaxer/lane1beta/commit/ed84b4182e2f52fc4884d1815e2d8735676bdc18):
  actual `KnowledgeBody`, `extract`, `align`,
  `project_batch_current`, `rank_context_product`.
- [Yellow GY12](https://github.com/GitMaxer/lane1beta/commit/b7425802ec61d9bb837085cf85cdb4022ee29adc):
  actual `certified_left_regular_read`, независимый
  `verify_left_regular`, `caller_catalog_pin`, `direct_hkb_read`.
- [Требуемый самим Yellow pinned HKB Ultimate](https://github.com/GitMaxer/lane1beta/blob/a262b357b862b295c8ecb9396e82ceeb407b2b15/hkb/core.py)
  `hkb/core.py`: Git blob `c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31`,
  SHA256 `68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`.

Получено 36 запиненных файлов (код/отчёты и транзитивные зависимости).
Git blob SHA1 каждого сверяется с полученным GitHub значением;
Yellow дополнительно связывает выполнение фактических HKB функций
с зафиксированным кодом. Ни один source-файл не переписан.

**Существенная граница:** геометрическое экспериментальное
Orange KnowledgeBody и Ultimate HKB Map — разные реализации
authority. В стенде они согласованы лишь заранее заданными
синтетическими именами сущностей. Это не production identity,
Fact↔Page/Event link, release lease или нативный owner. Geometry
имеет доступ только к собственной книге геометрических наблюдений;
Yellow — только к полному графу типизированных фактов. Не
превращаем геометрические pins в фактические source receipts.

## 2. Сравнение равной информации

6 свежих независимых fixture seed (smoke 27331 исключён),
в каждом 12 FIT, 6 validation, 6 независимых held queries,
32 held кандидата. Две области (2D и 4D), трансформации
fit/validation до новых запросов; масштаб только FIT. Для каждого
запроса заранее случайно задано ровно 16 кандидатов,
без геометрического поиска вне этого множества. Выбираем top-5.
Оба метода получили один и тот же поднабор, context shares,
квалифицированные координаты, current source pins и роли.

**Сильный flat control:** непосредственно берёт результат
реального `project_batch_current` для того же фактора после
квалификации (без лишней сортировки отдельных факторов), затем
составляет единый вектор из локальных координат, умноженных
на sqrt(share)/scale. Orange G32 вычисляет:

```
D² = Σ_i share_i * ||x_i - q_i||² / scale_i²
```

Это математически тот же квадрат евклидова расстояния для
масштабированной конкатенации. Наличие раздельных областей и
контекстного зонирования удобно для интерфейса и provenance, но
не даёт дополнительной информации по сравнению с этой flat
реализацией. Без нового оператора взаимодействия ожидать
превосходства некорректно.

### Фактический результат

| Показатель | Orange G32 | Сильный flat |
|---|---:|---:|
| Held запросы | 36 | 36 |
| Candidate rows (36×16) | 576 | 576 |
| Top-5 / порядок всех 16 | **36/36 точных совпадений** | **36/36** |
| Кандидатных строк с идентичными pins и ролями | 576/576 | 576/576 |
| Factor rows | 864 | 864 |
| HKB qualification calls за один полный batch по всем панелям | 1 344 | 1 344 |
| HKB inspected | 1 344 | 1 344 |
| Local batch cold median | 73,67 мс | 69,60 мс |
| Local batch repeat median (12 вызовов) | 76,17 мс | 70,20 мс |

Максимальное расхождение расстояний FP64 — 1,78×10⁻¹⁵.
Повторные чтения не меняют authority, но квалификация повторяется:
по 224 реальных HKB reads на панель и вызов (112/фактор),
N=56 anchors × 2 regions × 2 factors. Создание исходных
карт отдельно потребовало 1 344 HKB reads, median fixture setup
129,49 мс, median time двух alignment 6,42 мс.
Ни один кэш не использован как замена проверки текущего источника.
Actual G32 source revoke test: зависимые positive-share факторы
отказали, zero-share query в другой области сохранился.

## 3. Сравнение logical complete read

На каждой из 36 held геометрических сцен построены четыре
варианта actual Ultimate HKB Map с индексом:

1. Нормальный: typed seed → две цепочки переходов, 3 endpoint
   из raw-simulated latent near group (не из измеренного rank).
2. Held reassignment: последний endpoint заменён независимым
   latent-far объектом внутри caller candidate scope, но вне top-5.
3. Held outside-scope: последний endpoint заменён объектом вне
   всех 16 caller candidates данного запроса.
4. Functional contradiction: прямое observed head, поддерживаемое
   независимым seed, + второй несовместимый head дальнего объекта
   вне top-5. Функциональный role не передаётся в left-linear
   грамматику, а проверяется actual Yellow facade / HKB read.

Для 1–3 — явная допустимая mutual left-linear грамматика:
`reach ← seed`, `next ← reach, step`, `reach ← next`.
GY12 global_suffix producer и независимый closure verifier.
Неопубликованные выводы остаются условными, не HKB facts.
Все три **безопасных** стратегии использовали полный
неизменённый Map, один и тот же verifier и одинаковый cap.
Geometry здесь — ранжирование, **не** доказательство
исчерпывающего множества. Ни flat, ни Orange не заявляют
complete до полной независимой проверки.

| Проверка | Итог |
|---|---:|
| Нормальный latent-near fixture, все 3 endpoint в top-5 | 36/36 |
| Reassigned внутри 16, endpoint вне top-5 | 36/36 |
| Reassigned вне 16, endpoint вне shortlist | 36/36 |
| Functional contradiction вне top-5 | 36/36 |
| Full exact verifier vs flat и Orange (144×2) | **288/288 exact** |
| Geometry-arm обязательная проверка полного графа | 288 |
| Из них реальный пропуск endpoint/противоречия | 216 |
| Низкий cap → unresolved, без выданного partial | **144/144** |

Normal 36/36 — намеренно благоприятный synthetic fixture,
не доказательство реального semantic discovery. Пропуски
на adversarial reassignment заданы экспериментом и показывают,
что геометрическое исключение не является отрицательным
логическим доказательством. Число 216 — постфактум диагностические
пропуски в двух ranker-руках, **не** число предварительно
обнаруженных скрытых endpoints. В реализации полный verifier
обязателен и тогда, когда shortlist случайно правильный.

### Независимая проверка недопустимых shortcut

- 108/108 restricted-world closure receipts не принимаются
  как результат полного мира: другое состояние authority.
- На 72 adversarial closure cases действительный **current pin**
  и настоящие оставшиеся source receipts сохранены, но один
  endpoint искусственно удалён из output: 72/72 отказ
  `output_not_exact`.
- Если удалить ещё и соответствующие tree states, всё ещё
  используя current pin и актуальные оставшиеся receipts:
  72/72 отказ `missing_enabled_product_state`.
  Следовательно, простой digest/re-pin не подменяет полноту.
- В 36/36 functional conflict ограниченный shortlist-only
  Map **ложно относительно полного мира** выглядит
  `supported` (вторая несовместимая запись исключена).
  Полное фактическое HKB read — 36/36 `map_conflict`.
  Это invalid ablation, а не утверждение о дефекте HKB
  (фильтр действительно изменил исходную authority).
- Closure cap 128 (включая fresh caller pin) — все 108
  запросов `work_limit`, без сертификата/endpoint.
  Direct HKB visible cap 10 — все 36 `visible_work_budget`,
  без частичного Answer.

## 4. Реальная стоимость полного чтения

Суммарные live counters **на одну стратегию**, 108 closure +
36 functional conflict. Для Orange и flat те же числа;
не считаем 3 arms как независимые graph worlds:

| Counter | Exact без геометрии | Flat+exact | Orange+exact |
|---|---:|---:|---:|
| Actual Map.lookup calls (вкл. verifier) | 1 368 | 1 368 | 1 368 |
| Actual rows exposed | 756 | 756 | 756 |
| Caller catalog pin work | 3 132 | 3 132 | 3 132 |
| Closure producer work | 23 868 | 23 868 | 23 868 |
| Independent verification work | 23 112 | 23 112 | 23 112 |
| Closure all work incl pin | 50 112 | 50 112 | 50 112 |
| HKB direct visible work (отдельная метрика) | 648 | 648 | 648 |
| HKB direct validation units | 108 | 108 | 108 |
| Geometry qualification HKB reads | 0 | 1 344 | 1 344 |

Core Map.lookup подсчитаны отдельной наблюдательной
`sys.setprofile` репликой (код функций и authority не патчены;
вывод наблюдательной реплики точно равен обычному вызову).
Не складываем разные logical/geometry units в искусственный
общий счётчик. У HKB direct facade внутренний proof work не
полностью метрирован, поэтому его visible units не равны
closure-work units. Сильнейший дополнительный direct baseline
raw actual indexed HKB read на конфликте — 72 lookups/108 rows
за 36 запросов, median 0,0150 мс, против facade с дополнительной
проверкой 0,0864 мс median.

Сумма отдельных timed компонентов всех 144 логических сценариев,
с одним batch rank на панель для обеих геометрических рук:

| Компонентное время | Exact | Flat+exact | Orange+exact |
|---|---:|---:|---:|
| Cold (fresh caller pin) | 45,55 мс | 480,18 мс | 496,18 мс |
| Repeat (current immutable pin, новая проверка) | 30,10 мс | 487,40 мс | 497,26 мс |

Это измерение небольшого detached CPU fixture, а не
throughput организма. Timings не включают общую генерацию
Map и отдельное initial построение geometry; сумма
компонентных измерений, не единая аппаратная оптимизация.
На таком узком indexed запросе геометрия добавляет цену,
не сокращая точное чтение. Нельзя обобщать этот результат
на крупные fuzzy retrieval или плотные graph-search задачи.

## 5. Практическое архитектурное решение

1. **Быстрый известный typed lookup / closure**: прямой индекс
   и самый сильный exact Yellow, без обязательной Orange
   квалификации. В данной постановке точный baseline дешевле.
2. **Ориентация и подготовка альтернатив**: Orange оправдана,
   когда действительно требуется reorientation, а не
   известный relationship key. Она может предложить
   относительный порядок, но не исключить факт из проверки.
3. **Склейка должна стать экономически полезной**: нужны
   кандидаты или раннее решение с независимым свидетельством
   полноты, либо явно неполный hypothesis mode; сравнить
   high-fanout/expensive search при одинаковой информации,
   отдельно стоимость квалификации и typed verification.
4. Отдельно разработать production authority link. Не переносить
   synthetic identity map в native RACR/ASAP как источник знания.
   Полная семантическая генерация и нейроморфная эффективность
   данным экспериментом не проверены.

**HOLD как обязательный комбинированный readout.** Само
сотрудничество двух интерфейсов возможно в detached fixture,
а границы ответственности подтверждены реальным кодом.
Необходимость обязательной геометрической стадии не доказана.

## Воспроизведение

Python 3.10+ / NumPy, только CPU.

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_joint_c01.py
OPENBLAS_NUM_THREADS=1 python joint_c01.py --out result.json
```

6/6 новых регрессий: source pin + executable binding;
равная source lineage и explicit scope; actual revoke;
current-pin omission rejection; конфликт за shortlist;
полный detached fixture. Протокол `PROTOCOL.md`, точные
источники `SOURCE_MANIFEST.json` + `pinned/`,
результаты `result.json`, предыдущие smoke/вариант отдельно.
Никаких изменений GitHub/Kaggle.
