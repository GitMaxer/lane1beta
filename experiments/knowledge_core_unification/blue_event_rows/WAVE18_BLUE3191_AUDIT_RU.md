# Wave18 — полный повторный аудит Blue03M seed3191 (без повторного обучения)

Основа: `71b25377522fa0ae8b27dd7034582876d52f50f7`; фактические три CPU-архива Wave17 не изменены. Раньше `audit.py` искал true/eval только в верхнеуровневых записях `scoped_cleanup`. В действительности все 224 записи swap/train на верхнем уровне принадлежали трём волнам обучения, а 144 true/eval находились внутри 48 post-A панелей. Из-за неверного уровня парсинга финальный сравнивающий аудит не завершался. Это ошибка проверки, а не отсутствие третьего прогона.

Исправление: фаза определяется окружающей записью и хронологией, а не самодекларацией `geometry.phase`; один и тот же родительский ключ должен совпадать с наблюдаемым источником дочерней записи. Проверяются точный binding, реальный `mixed_q == actual_q_sha`, все исходные ID токенов, исходные UTF-8 byte spans, отдельные роли и наблюдаемый токен места (пин фиксированного словаря GPT-2 именно для этих шести литералов, не универсальная BPE-разметка). Отсутствие хотя бы одной post-A панели или её обязательной геометрии, повтор панели или точного cleanup в одной волне/панели, перепутанная фаза, чужой источник, подмена роли, литерала или hash вызывают отказ. Исторический seed3079 из двух baseline-веток допускает старые записи без assignment/phase только явно, без распространения на современные записи либо swap.

`reaudit3191.py` заново проверяет исходные незапакованные JSONL строго по SHA256, записанным до ремонта. Полное сравнение `chronology.py` использует уже проверенную хронологию того же аудита. Дополнительное отдельное чтение panel-строк заново соединяет 16 held ключей всех трёх arms и сопоставляет проверенные first-score hashes, winner/rank, actual decisions, authority, уникальность следа и EOS. 28/28 unit tests; успешно повторно проверены также обе неизменённые исторические raw-записи 3079 (held exact 8/16 vs 15/16, held pairs 0/8 vs 7/8).

## Реальный результат 3191, подтверждённый полным аудитом

Общий pristine anchor `01544de9071d505591eb6ebbdb9907fcaad7f8e095c77f30b26aeb67278ad489`, runtime digest `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. Все 3/3 chronological gates прошли; полная проверка 343 full-vocabulary 50 257 score arrays (307 eventful), включая точный score SHA, argmax/rank для eventful решений и rollback. В каждом arm 960 train ticks, 192 teacher positions; actual scored и eval ticks различаются.

| Arm | Train exact | Held exact, естественный EOS | Полных held пар | Held onset | Held authority / trace | Actual scored | Eval ticks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scope only | 4/32 | 2/16 | 0/8 | 4/16 | 16/16 | 183 | 512 |
| True geometry | 30/32 | 15/16 | 7/8 | 16/16 | 16/16 | 184 | 514 |
| Training-only swap | 0/32 | 0/16 | 0/8 | 16/16 | 0/16 | 185 | 463 |

**Итог предзарегистрированного gate: `NOT_QUALIFIED`**. Преимущество 7/8 пар наблюдается, но нет равного полного event/authority/trace availability. Контроль swap не устанавливает чистый причинный вклад геометрии, так как утрачивает авторитетный ряд; scope часто не выдаёт eventful onset. Из 13 дополнительных held точных ответов 12 приходятся на 12 scope-eventless запросов (scope 0/12 → true 12/12) и только 1 на 4 общих eventful (scope 2/4 → true 3/4). Это описательное разложение после воздействия, не независимый причинный эффект. У swap нет ни одного общего authoritative held запроса (16/16 eventful и EOS, 0 first-correct). Единственная ошибка true: `heldout-1-0-giver-south-2`, ожидаемый pink, выдан только EOS при наличии onset. Отрицательные и revoked источники по-прежнему не получают authority. Не видели новых фактов и не доказали перенос за пределы фиксированного набора знакомых фактов.

`WAVE18_BLUE3191_REAUDIT.json` хранит компактные результаты, точные raw pins, независимый paired-key join с полными denominator, mechanistic availability и индивидуальными decision IDs. No native run, no data change, no release authorization. Повторить только проверку (не запуск):

```bash
python experiments/knowledge_core_unification/blue_event_rows/reaudit3191.py /path/to/archived/results --out /tmp/blue3191-reaudit.json
```
