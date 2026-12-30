# Blue HMCE×UKC V11 — нативный read-scope адаптер V10

## Что реализовано

Новая экспериментальная обвязка `native_read_v11.py` сохраняет реальные
методы Flat и не заменяет сенсорную VSA, ACh, SDR, CA3, физические такты,
Mesh или SLL. Не меняет основной код организма и замороженные V1–V10.

- Фактический BPE свидетель восстанавливает точный исходный UTF-8 из
  runtime tokenizer, полные occurrence IDs и собственную версию источника.
- В рамках одного владельца/потока и одной подготовки источника V10 строит
  независимые планы primary, fallback stimulus и fallback SDR. Фактический
  порядок stock ID восстанавливается из точного исходного BPE; неоднозначность
  — отказ, а не угадывание.
- Оригинальный stock compute/transmit вызывается один раз с фактическим
  доставленным списком. Весь fallback address код остаётся нативным.
  Хэш возвращённого вектора и SDR сверяется с независимым cap observer;
  на SDR — с фактическим cleanup.
- Sidecar-only вычисляет исходную геометрию, ничего не передавая в физический
  контур. При отдельном явном transport-флаге one-pole геометрия может
  применяться ДО оригинальной подготовки, только для проверенного полного
  источника и без конкурирующего native contrast. Multi-pole, неизвестные и
  неподдерживаемые источники сохраняют stock; нет автоматического второго
  события/удаления query clause.
- V10 принимает live G7 cleanup certificate только от действующей внешней
  обвязки; внешняя G5b Gate допускается в read-only scope без обучения,
  без выбора ряда и без teacher ID. Не устанавливаются автоматически.
- Cap связывает исходный запрос, фактическое preparation q/poles,
  однофазный decoder q (когда был), точную последовательность тактов и
  физический frame, и реальные stimulus/SDR хэши. V10 физическая receipt
  не формируется при неполном свидетельстве. Нет authority на запись
  ответа, веса или осваиваемую связь.
- Нативное включение V9 weighting намеренно НЕ реализовано: внутри stock
  `compute_stimulus_vec64` вес ACh приватен, а подмена результирующего
  analog не доказывает фактическую доставку предложенного веса.
  Флаг weighting выдаёт явный отказ и сохраняет stock.

## Квалификация компонента (не результат физического организма)

6/6 PASS: настоящие закреплённые методы Flat clause/CA3/compute/query,
настоящий независимый cap observer; VSA/chemistry/life/frame здесь
синтетический, детерминированный fixture, не полный нативный owner.
Проверены точное равенство stock/default/sidecar, точная эквивалентность
V10 preserve и непосредственно G8 FilterScope (включая реальные вызовы
методов Flat, выходные тензоры и cap), парный бюджет occurrence count sham,
отказ unknown даже при включённых флагах, позитивный one-pole transport
до preparation, отрицательное намеренное повреждение cap SHA.

Public GPT-2 BPE, frozen V10/Flat/компоненты G7/G8/прочие зависимости и
текущий runtime hash: preflight PASS. Все реальные native source SHA
закреплены в `V11_SOURCE_PINS.json`. Образец 48 независимых FIT/CAL source
наблюдений для source-only enrollment, 10 held источников (два ref contrast
pair, два mass contrast pair, два unknown). Ранее доказанные synthetic
V7 результаты не считаются результатом нативной сети.

## Проспективный нативный read-only эксперимент, seed3581

По 10 read-only генераций в stock_bare, wrapped_default, sidecar_only,
v10_preserve, v10_sham; только 8 поддерживаемых в прямом G8 preserve
(для неизвестного direct G8 не имеет того же scope). Всего 58 read-only
панелей, 4×256 CPU, 50,257 BPE, max2 token budget, seed3581. Zero lessons,
zero teacher IDs, zero writer, source-observer state только sidecar.
Фиксация полного ранжирования и физики нужна для parity, не для language
accuracy. Сравнение включает exact q/pole/rank/receipt/event signature;
основной нативный gate — 24 парных exact stock checks, 8 exact direct G8
checks, совпадающий cardinality каждой реально реализованной точки
preserve/sham, exact owner/W/tick rollback после каждой панели.
Пассивная диагностика считает невозможную complete receipt отказом,
а не успехом; cap source и physical validation по-прежнему обязательны.

Запуск только с согласованным слотом реального owner:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/knowledge_core_unification/blue_hmce_engineering/run_native_v11.py \
  --repo "$PWD" --assets /tmp/lane1-ask-assets --out /tmp/blue-v11-3581.jsonl --seconds 1200
```

Никакой новый нативный owner не был запущен в данном инженерном стриме.
Кандидат ещё не квалифицирован на реальной физиологии; включая
внешние G5b/G7, optional transport и V9 weighting. Не заявляется улучшение
приобретённого знания, retention, EOS или свободной речи; это
квалификация безопасного входного seam adapter для следующей реальной
проверки. Все флаги по умолчанию выключены. 
