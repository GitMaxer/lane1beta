# V4 — перспективная панель наблюдаемых факторных контрастов для нативной проверки

## Причина
V3 на реальных read 516D отказался по причине сцепления факторов и недостатка независимых групп. Нельзя исправить это увеличением ранга SVD и проверкой на тех же примерах. Нужно заранее создать источники, в которых роль и ориентация, поверхностная форма и контекст, A/B-свойства и идентичность действительно варьируют независимо. V4 не является новым декодером и не утверждает, что организм самостоятельно извлекает эту грамматику.

## Реализация
`crossed_panel.py` — детерминированная, строго fullmatch-грамматика. Источник содержит двух участников, явно обозначенный стабильный ref каждой сущности (R00–R11), имя, измерение mass, две буквальные категории, маркеры отношения, контекст Dawn/Night и буквальный вопрос. Имена могут быть омонимами различных ref, а изменение имени одной сущности сохраняет ref. Parser не выбирает участника по вопросу; возвращает оба. `observations(src)` выдаёт обе V1 Observation с якорем из буквального ref, A числа, B категории и display-name, роль/контекст/траектория из реально наблюдаемых span. Никаких teacher token ID, скрытых role labels или source identity метаданных в геометрии. Грамматический порядок sender/receiver задан **самой контролируемой грамматикой**, не результатом самостоятельного языкового обучения. Не переносить этот claim на естественный текст.

`factors(raw)` даёт 8 точных факторов V3:
- identity_set: пара явных ref, одновременно group-axis; одна группа = две независимые сущности;
- orientation: rank order ref в фактических ролях при неизменном составе;
- template: полный byte-mask переменных span, остаётся точная поверхностная рамка;
- context: буквальный Dawn/Night, независимо от шаблона;
- query: буквальный вид вопроса, независимо от ориентации;
- quantitative, categorical: значения A/B в каноническом порядке ref;
- alias: имена в том же каноническом порядке ref.

`required_response(raw)` отделён от parser/factors/observations: A — каноническое имя, B — произвольный цвет badge, которого нет в исходных байтах. Сходство A-ответов у омонимов намеренно; независимость идентичностей проверяется в B, где цвета различаются для каждого ref. Не считать незнакомые ref и badge уже приобретённым знанием. `read_witness` — адаптер для внешне проверенных **фактических** read, не аттестация физического происхождения произвольного массива; native runner обязан проверить реальные bytes/SHA/состояние владельца.

## Точное покрытие
В каждом A/B 160 независимых source strings: FIT48 / CAL48 / held64, по две непересекающиеся ref-pair семьи в каждом split. FIT/CAL по 24 битовых конфигураций на семью: foldover star + 8 фиксированных balancing rows для точного баланса orientation XOR query (16-row foldover сам по себе даёт 3:1 смещение ответа; сохранён initial failure). Все семь бинарных факторов имеют точный 50/50 баланс внутри каждого split. Ответы баланса A: FIT24+24, CAL24+24, held32+32; B: FIT12×4, CAL12×4, held16×4. Held содержит ещё 8 конфигураций, отсутствующих в FIT/CAL, по 2 источника на конфигурацию; два held ref-family не видны FIT/CAL. 

| фактор | FIT disjoint pairs | CAL disjoint pairs | held disjoint pairs |
|---|---:|---:|---:|
| identity_set |24|24|32|
| orientation |4|4|12|
| template |4|4|12|
| context |4|4|8|
| query |4|4|8|
| quantitative |4|4|16|
| categorical |8|8|16|
| alias |8|8|8|

У всех пар ≥2 независимых групп в каждом split; no source reuse внутри каждого фактора, алгоритм выбора совпадает с V3 (проверено отдельным тестом на константных **синтетических** read: структурное покрытие идентично, все факторы отказались ввиду отсутствия сигнала). Нельзя суммировать эти пары по факторам как независимые физические опыты: источник повторяется между факторами.

Дополнительные 32 composition eval-only строки на фазу (4 известных FIT/CAL family ×8 новых смешанных комбинаций), не пересекаются по байтам с основной панелью. Из-за известных групп **не являются** независимым V3 held и запрещены в read_witness. Для native generalized acquisition отделить их от неизвестных идентичностей held-group. Есть `pilot_inventory(phase)`, 72 строки/фаза, 24 FIT+24 CAL+24 held: по 12 на группу, точные 2 disjoint pairs минимум на фактор (identity_set12), ≥2 независимых групп, баланс целевых ответов, но **не** полный marginal-factor 50/50. Только read-only preflight при CPU budget, не подмена основной equal-dose causal проверки. Опциональный full factorial 128×6/фаза доступен через `inventory(..., full=True)`.

## Нативный протокол следующего шага
Сохранить owner/seed/W/time, снять actual read first-token на фиксированном состоянии, не вмешиваться в generation. Заполнить V3 только FIT/CAL; unknown/unavailable/confounded отказ. При реальном подтверждении CAL rank/capture/sham & nuisances отдельно evaluate held no-fit. Затем native write experiment stock/norm-sham/direction-sham, matched actual write budget, old/free first token/continuation/EOS и композиционная eval-only панель; A/B order 2+, новые badge unknown не интерпретировать как ошибку удержания. До независимой физической квалификации V4 — только дизайн источников.

## Воспроизводимость 
12/12 CPU unit checks, включая exact one-factor binary perturbation на обоих фазах и всех 6 группах, homonym/alias split, parser refusal, no query role selection, no target label injection, same V3 pair counts, independent groups, баланс. Размеры/пары/полные raw bytes/SHA и observation receipts в crossed_panel_result.json. 0 native read, 0 native updates в этом V4. 
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_crossed_panel.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 crossed_panel.py --out crossed_panel_result.json
sha256sum -c CROSSED_SHA256SUMS
```

## Интерфейс G1 relation admission
Source совместим по полям source_id/revision/raw/split/phase/template (template вычисляется из parser). `relation_key(raw)` возвращает hashable tuple ("parcel_transfer", exact context, role-ordered (ref,mass,kind,texture) для обоих участников) или None. Никакого вопроса/teacher в ключе; смена alias/template/query ключ не меняет; смена orientation, context, A/B меняет. Семантика parcel_transfer задана конечной грамматикой. `relation_eval(phase)` разделяет известные ref composition на 16 новых source/paraphrase известного отношения, у каждого есть противоположный template среди FIT/CAL, и 16 совершенно новых relation combinations, ключи которых отсутствуют FIT/CAL. Именно эти панели пригодны для раздельной проверки G1; количество независимых реальных наблюдений не следует выводить из искусственно сгенерированных форм.
