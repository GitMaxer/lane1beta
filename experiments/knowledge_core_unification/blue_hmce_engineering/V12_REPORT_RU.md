# Blue HMCE×UKC V12: причинно ограниченный source-local credit на нативном W

## Задача и механизм

P6/G5b показал: различение CA3-адресов и физическая геометрия недостаточны,
поскольку teacher trajectory и free trajectory расходятся даже при
совпадающем исходном запросе и cue. V12 не меняет считывание или
маршрутизацию, не добавляет logits, не подаёт целевые токены на вход,
не выбирает ряд CA3. Новая опциональная точка **только обычного
нативного обучения**: фактический read×error на существующем writer W.
Архитектурная гипотеза — улучшить направление локального закрепления
на основе реально наблюдаемого teacher→free расхождения, установив
связанность с независимой source-only геометрией V7.

- Exact runtime и native `SpikingLanguageLoop._learn_token` SHA; исходный
  текст клонируется без изменения AST. Лишь binding
  `_update_projector` в отдельном namespace замещается обвязкой.
  Оригинальный writer вызывается один раз, с обычным teacher score error.
  Mesh, SLL forward, apical, temporal and recurrent credit, native selection
  и все предшествующие операции — stock. Не заменяется `learn()`.
- Реальный валидированный native prediction перед credit consumption,
  actual read, полные scores FP32, `error` SHA с точной проверкой
  `-softmax + ordinary teacher onehot`, actual source/lesson/BPE,
  положение/фактический onset, физические frame tick и active zones;
  native `readout_applied_delta_norm`. Никаких дополнительных forward
  внутри teacher step.
- Плиточная независимая реконструкция ожидаемой FP32 операции native SGD;
  точное before/after SHA W, actual rounded delta SHA и норма. Полная
  W не клонируется для расчёта ожидаемой delta. Полученный writer
  post-hash ДОЛЖЕН совпасть с реконструированным; ошибка — остановка.
  Для RMSprop/decay (иной бюджет) активная коррекция отказывается.
- `ResidualModel`: frozen V7 source-only код обеих сущностей,
  исходный порядок/роль/facet, реальный read до native teacher update
  и реальный free read на той же буквальной реплике, только один общий
  фактический момент с пустым prefix. Не используются teacher response,
  answer/held IDs, logits/error, accuracy или фиксированный внешний phase
  label при fit. Более поздние позиции сохраняют stock matched update.
  Fit ridge из разности нормированных реальных teacher/free reads.
  Отдельный source-deranged контроль (групповая перестановка только FIT
  source IDs), общий mean residual control. Independent CAL refs:
  в **каждой** группе минимум 4 источника, median actual cosine gain
  >=.01 против native teacher read и >=.005 против каждого equal-angle
  контроля. При недостаточной поддержке, unknown/eval source, конфликте
  или вырожденном контроле — точный stock read. Бюджет fit и sham
  одинаков; баланс неравной eventful FIT support по заранее определённому
  source-ID порядку, без чтения результата. Отброшенные source IDs в
  receipt; при недостаточном числе источников — отказ.
- Связанный residual предлагается только в tangent-компоненте
  native read; candidate/sham совпадают по фактическому углу, норме,
  decoder-axis projection и отдельному необязательному protected span.
  Угол <=.15 в prospective runner; guard-проекция старых read
  математически сохраняется при вращении остатка (а actual FP32 —
  проверяется в допуске). Guard реализован и проверен отдельно, но
  не включается в основной runner и пока не доказано native retention.
- Доза native SGD сравнивается по реально применённой W-норме, не
  только по заданному gain. Matched stock, candidate и source
  derangement получают общий prospective cap из stock calibration.
  Не увеличивается исходный native gain. Eventless не пишет вообще;
  межармовая matched qualification требует все сопоставленные реальные
  уроки/дозы/физические такты и отмечается отдельным gate.

## Проверки (не полноценный организм)

7/7 PASS. Использован реальный pinned SLL predict→learn и оригинальный
native writer, tiny существующий synthetic cortical fixture (не native
Flat owner). Полное логическое состояние SLL после пассивного stock
наблюдения byte-exact равно bare stock. Actual native W delta
reconstruction совпала по hash и norm. На одном actual fixture с
синтетически обученной картой candidate и sham имели различные write
read, одинаковые native teacher read/scores SHA, actual W dose .02
в пределах 1e-6; eventless сохранил W абсолютно. Guard/protected
subspace и угол проверены математически. Constructive detached source
law: 12+12 CAL, median gain .01114/.01118, против source-deranged
+.01738/+.01719, против shared +.01683/+.01687; случайный закон
отклонён. Held source forbidden, недостаточные группы — отказ.
Это инженерное доказательство механизма/валидатора, НЕ native semantic
прирост. Source/assets/runtime preflight PASS 80+32.

## Нативный prospective seed3601 — два режима

`--phase-witness-only`: fresh actual 4×256 CPU, 50,257 BPE. Строгий
4-lesson bare stock vs passive V12 parity из одного pristine snapshot,
включая bytes полного owner/W/actual pair credit и clocks. После restore
ещё 4 независимых source ровно одной роли/группы на probe: free
evaluation от одного owner, exact rollback, обычная single-lesson
teacher из того же owner, cap actual first read до W update и actual
early physical frame sequence. Снова exact rollback. Сравнить actual
native q/poles, ordinal physical input/Mesh/router/weights, active,
position/prep flags. Teacher W before равен тому же исходному W.
Нативные политики free/teacher (full-window/recovery/release) различны;
опыт не изолирует каузальность одного флага, зато устраняет различие
исходного owner и исключает persistent native writer update между
сравниваемыми чтениями. Только read/teacher phase witness; no efficacy.

Full: независимо научить 8 известным ref скрытым arbitrary badge на
16 direct prompts ×2 waves, строго проверить оба held direct
шаблона для каждой ref. Далее 32 literal V7 train sources (2 FIT и
2 CAL ref-disjoint группы, по 8) same-owner free/teacher pair
с exact rollback каждого temporary lesson. V12 calibration gate
на actual teacher→free read geometry, не на правильности badge.
Все наблюдаемые teacher/free scores отдельно в аудите, never fit.
Четыре экспериментальных arms из одного restored owner:
stock_observe, stock_matched, source_residual, source_deranged, 48
обычных relation teacher lessons каждый. При CAL refusal два последних
не запускаются, т.к. буквально matched stock. Held 32, seen 16,
direct held16 evaluated full vocabulary, free first/full/EOS,
per-ref previously acquired component retention; held truly learned
transfer допускается только если direct-prior пройден для queried ref.
Неизвестный ref без учителя, negative/no-answer diagnostic. Отдельно
маркируются familiar paraphrase/new relation/new composition, а direct
приобретение не гарантирует комбинирование. Guard не включён в эту
первую физическую квалификацию.

Exact command from Blue root, только при авторизованном native slot:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/knowledge_core_unification/blue_hmce_engineering/run_acquisition_v12.py \
  --repo "$PWD" --assets /tmp/lane1-ask-assets --out /tmp/blue-v12-phase-3601.jsonl --seconds 1200 --phase-witness-only
# full separately:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/knowledge_core_unification/blue_hmce_engineering/run_acquisition_v12.py \
  --repo "$PWD" --assets /tmp/lane1-ask-assets --out /tmp/blue-v12-full-3601.jsonl --seconds 2400
```

Actual native Flat owner не запущен инженером. Полная квалификация
pending. Нет заявлений о native new knowledge/retention/free EOS,
нет default activation. V1–V11, main и peer HMCE branch не изменены.
