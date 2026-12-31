# P109 — независимая память scope, подавление интерференции, адаптивное расширение

P108 локализовал ошибку: пассивные конструкции воображаемого контекста
могут правильно обозначать грамматическую роль, но **не** содержат
свидетельство фактического события. Геометрия упоминаний и ширина
сами не определяют epistemic scope. P109 — исследовательский кандидат
для типизации источника (не третий HKB, не factual authority). Новый
авторский English BPE панель / проверенные GPT2 assets, никакой Flat,
физических тиков, естественного корпуса или собственных эмоций.

## Механизм

Независимые парные внешне типизированные source observations
(plain/marked) выделяют уникальную добавленную терминальную
последовательность BPE. Для двух независимых групп, согласных по
scope, запись адресуется как marker code. Словарь фиксированных
scope codes и оператор связывания — Θ. Ассоциации marker⊙scope
суперпонируются в M. Наполнение от source evidence отдельно от
Θ. Наблюдаемые шаблоны и provenance нужны для проверки допуска,
не для подстановки целевого scope. Неизвестный marker остаётся
unknown, отсутствие marker никогда не означает истинность.
Полученный scope_candidate не выдаёт факт или execution grant.

Декларация группы не даёт внешней аутентификации. Явные duplicate
raw pair, alias groups, revoked source, stale revision, спорные scopes
отказываются; согласованные ревизии исправляют scope при прежнем Θ;
старый snapshot неизменен. M в этом прототипе материализует
распределённый сигнал из immutable witness journal, не заявляем
экономию authoritative storage.

## Результат 1: реальная интерференция вычисления

6 наблюдаемых marker families, 8 новых clauses каждый, 3 seeds
9893/9901/9917 × 64/256/512. Идентичные запросы, фиксированный Θ.

| путь | новые (до: 288/288 unknown) | сохранение 144 старых |
|---|---:|---:|
| direct M unbinding | 288/288 | 8/144, 136 отказов interference |
| joint unbinding | 288/288 | 144/144 |

До добавления новых marker прямое чтение 144/144 правильное.
**Даже 512D не устраняет систематическую корреляцию маркерных
векторов** (общий префикс). Ни одна неверная scope-гипотеза не
выдана за результат: защитная сверка с source lane отказывала.

В joint solve все допустимые marker addresses × **все** фиксированные
scope labels образуют design (без witnessed значений labels).
Решение извлекается из того же M; проверка rank, condition≤32,
остатка, one-hot/simplex, затем независимой evidence lane.
Не используется exact table как fallback. 90/90 unmatched
контролей unknown. 9/9 revocation → insufficient, 9/9 conflict
→ conflict. 9/9 Θ неизменён, M digest изменён. Flat exact
typed witness reference также решает все известные scopes;
превосходство HDC не доказано.

## Результат 2: новая независимая панель на увеличенной нагрузке

12 новых marker strings (например «during sleep», «according to
hearsay», «as a conjecture»), независимые source groups, 4 новых
clauses на marker, seeds 9923/9931/9941. 60 candidate columns
на полном design. Не менять Θ и не увеличивать ширину автоматически.
Сначала 6 marker; затем 6 новых.

| width | monolithic joint after 12 | adaptive pages after 12 |
|---|---:|---:|
| 64 | 0/144, все отказаны condition/rank | 144/144, 2 страницы ×64 |
| 256 | 144/144 | 144/144, одна 256 |
| 512 | 144/144 | 144/144, одна 512 |

Адаптивная partition сохраняет ранее назначенные marker адреса,
при добавлении выбирает первую страницу с подтверждённым полным
rank и condition≤32, иначе расширяет число страниц. Страница
— отдельный dense association signal; запрос выбирает проверенный
marker key, а не scope label. 432/432 известных запросов новых и
защищённых marker после load, без неверных scope admissions;
9/9 layouts сохраняют старые назначения. Numeric signal 1024B
у 64×2 vs 2048B/4096B у 256/512. Это только numeric payload
(не source journal, codebook и вычислительный cache).
45/45 unmatched controls unknown. У monolithic 64D отказ по всему
workspace вместо ложного прочтения; более широкое пространство
или дополнительные страницы становятся feature-driven, не
догматическим D увеличением. Exact geometry / fit labels здесь
авторские; реальная семантическая scope-квалификация ещё не сделана.

3/3 unit tests: immutable known source, replay alias refusal,
revision/restore of label from paired witnesses, stale revocation,
no marker false fact, partition pin verification. Запуск:

```bash
export OPENBLAS_NUM_THREADS=1
python -m unittest -v experiments.knowledge_core_unification.purple_vsa2_scope_memory_p109.test_scope_memory
python -m experiments.knowledge_core_unification.purple_vsa2_scope_memory_p109.run /path/to/sha_verified_gpt2_assets
python -m experiments.knowledge_core_unification.purple_vsa2_scope_memory_p109.fresh /path/to/sha_verified_gpt2_assets
```

Сохранены raw aggregate negative direct results, exposure follow-up
и отдельная fresh panel. Scope partition opt-in, не активирован
в main/HKB facts/живой физиологии. Следующий шаг — проверка
неизвестных композиционных scope-переходов, не только exact
terminal phrase lookup, на натуральном независимом корпусе.
