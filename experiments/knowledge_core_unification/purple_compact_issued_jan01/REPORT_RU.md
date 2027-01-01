# PURPLE P7 — compact HKB при строгой source-complete issuance

Отдельный исследовательский адаптер. Не изменяет runtime, Authority Gate,
KnowledgeBody, Atlas, общий BodyInterface или список поддерживаемых TYPES.
Не выдаёт самостоятельного свидетельства знания; не предоставляет
нейронного действия, native learning или GPU-валидации.

## Механизм

P6 ранее проверял локальное обновление страницы с собственным SourceTracker.
Здесь такой параллельный источник полномочий **не создаётся**. Используется
существующий `BodyInterface.gate` из `purple_hkb_public_interface_jan01`,
который при bootstrap проводит строгий аудит фактического Atlas
(`purple_hkb_delta_issuance_jan01`, `purple_hkb_complete_issuance_jan01`).
Единственный источник действительной регистрации — оригинальный Gate.Issued.

- Epoch, идентичность текущего Issued, authoritative M generation, source
  directory seal, compact page manifest связаны в неизменном производном
  представлении. Даже если M digest и source root остаются неизменными,
  новый epoch аннулирует старое представление. При точном replay в том же
  epoch новое Issued также аннулирует старый объект. Простая подмена
  опубликованной view не даёт действительности: проверяется её регистрация
  у производного координатора и исходное Gate.current().
- Временный GateBridge только предоставляет геометрическому сборщику
  фактический pending cursor и invalidated addresses, вычисленные самим
  авторитетным Gate; никакого собственного журнала записи или свидетельства
  из этого не создаётся. Draft геометрии не публикуется для чтения до
  подтверждения исходным Gate.
- Полный rebuild проверяет точное множество всех источников, включая
  конкурентные адреса, и декодирует все поля независимо от Atlas.
  Инкрементальная sticky/flat проверка временно path-copy обновляет
  **существующий** старый авторитетный root: удаляет адреса исчезнувших
  страниц, проверяет новые адреса, строит compact descriptor root и требует
  точный совпадающий seal текущего Pending.root. Не хранится второй
  независимый авторитетный root. Проверяются все прежние page pins, а
  новое/изменённое содержимое обязательно восстанавливается из геометрии
  и сверяется с точными текущими source fields (mask+ordinal, вещественная
  погрешность ≤1e-8). Полный индекс кандидатов также проверяется при
  публикации. Нет обещания O(1) общей проверки страницы/манифеста.
- Кэш A/dual из P6 содержит только layout/seed/width, никогда значения
  фактов или source proof. При изменении маски/геометрии появляется
  новый structural signature и фактор строится заново; никакого
  неподтверждённого rank-update. Даже при повторном применении фактора
  обязательно проверяется настоящий текущий payload seal и Atlas field.
- Валидная source mutation и отказ memory budget — разные состояния.
  При превышении **совокупного** бюджета (включая источник) исходный Gate
  остаётся pending, прежние compact views не читаются. Общий интерфейс
  продолжает честно показывать факты и pending_memory независимо от
  недоступной геометрии. Повторный запуск требует явно допускаемого
  бюджета; валидное уже совершённое изменение источника не откатывается.
  Невалидная частичная транзакция откатывается самим Gate, прежняя view
  остаётся действительной.
- Постоянный raw M остаётся у исходного Gate. Compact derivative
  **не заменяет** авторитетный M, поэтому экономия относительно raw
  standalone здесь не заявляется. В wire-учёте включены raw authoritative
  M, его page pins, полный journal, source root leaf descriptors и модель
  32B на узел дерева, incidence metadata, compact pages+index+header.
  Python/RSS измерен отдельно, общий wire — модель сериализации, а не
  утверждение о точном внутреннем потреблении памяти Atlas.

## Проверка свежих миров

Сиды 21721/21731/21739; 24 skew, 48 mixed, 72 skew идентичностей и
независимый дубликат конкурента. Два независимых source witness, исходный
источник, обычное исправление, отзыв обоих witness, рост маски, добавление
single witness без квалифицированного нового знания. Три мира × пять
состояний; четыре режима: sticky, полный точный pooled rebuild, точный
context-local rebuild, сильный direct packed flat delta. Каждый режим
использует один и тот же Gate и одинаковый, зафиксированный по исходной
полной стоимости combined cap (83,183/235,051/224,304B соответственно).
Никакого выбора режима по будущим запросам.

Каждый из четырёх режимов:

- **726/726 положительных** и **24/24 отрицательных** адресных проверок
  всего корпуса. Наибольшая ошибка источника sticky/full 6.281e-9,
  context 3.787e-9, packed flat 9.459e-9.
- **123/123 семантических route проверок** эквивалентны общему
  BodyInterface по полному множеству конкурентов, pins, proof, coverage,
  support, консервативному статусу и выбору только при наличии права на
  кандидатный выбор (42 candidate-only, 36 numerical-abstain, 30 ambiguous,
  15 unknown). Средствами compact view не выдаётся дополнительное
  решение: возвращаются все кандидатные строки, а контрольное решение
  рассчитывается по неизменным порогам общего интерфейса. Наибольшая
  разница distance sticky/full 1.872e-9, context 9.889e-10,
  packed flat 5.124e-9. Не заявляется обучение семантики или превосходство
  на реальном Ziwago.
- Single witness advances epoch without changing qualified raw M digest
  and source root; прежние view отказали, новые успешно выданы.

| Режим | Медиана draft rebuild, ms | 1 / 4 / 16 запросов, ms | Новых source field verification за churn | Узлов transient root |
|---|---:|---:|---:|---:|
| Sticky | 50.04 | 2.146 / 3.884 / 5.640 | 229 | 2,944 |
| Full pooled | 2,838.47 | 2.175 / 3.844 / 5.504 | 579 | 3,166 |
| Full context | 196.48 | .740 / 2.135 / 5.830 | 579 | 3,166 |
| Packed flat delta | 1.83 | .546 / 1.297 / 3.971 | 6 | 165 |

Общая транзакция источника, raw refresh и Gate.issue дополнительно
обязательны для всех режимов, не включены в индивидуальный draft столбец.
Сама проверка старых page seals и глобального generation остаётся
линейной. Acquisition source checks (отдельно от final verification):
sticky 316, full/context 1,257, flat 6. Sticky reused 19 неизменённых
страниц; flat 573 отдельных записей. Path-copy узлы sticky уменьшаются
лишь ~7% против full root rebuild, потому что крупная страница включает
много фактов; у flat ~95%. Без изменения квалифицированных фактов
sticky/flat строят 0 новых root nodes, full всё равно проверяет все
источники. В 24-record одном pooled page path-copy порой дороже полного
root, и это отражено в raw данных. Полный контроль прежней версии
`results_full_root.json` сохранён отдельно; причинный выигрыш времени
только в той степени, в какой подтверждены фактические изменённые
page/source/root counts.

### Полная стоимость, а не только compact wire

| N | Raw authority+source+index (B) | Sticky combined (B) | Full pooled | Full context | Packed flat combined |
|---:|---:|---:|---:|---:|---:|
| 24 | 52,860 | 59,404 | 59,393 | 63,270 | 60,398 |
| 48 | 164,880 | 182,681 | 182,670 | 184,764 | 181,556 |
| 72 | 146,118 | 164,309 | 164,298 | 176,167 | 167,479 |

Sticky initial cold draft 380ms/2.85s/8.61s; direct flat 18.5/54.5/55.5ms.
При N72 отзыв одного адреса sticky draft ~87.9ms, full pooled 7.70s,
full context 206ms, flat9.6ms. Mask growth sticky ~302ms (локальный
fallback), pooled 8.43s, context 211ms, flat4.5ms. Sticky сравнивается
с полным rebuild и действительно уменьшает repair latency в pooled
геометрии, но контекстная полная перестройка иногда выигрывает, а
прямой packed flat существенно быстрее для точного адресного чтения.

Отдельный процесс для каждого режима, независимый seed 21751 (48 mixed):
авторитетный raw+source wire =165,362B. Sticky combined183,180B,
full183,169B, context185,263B, flat182,059B; RSS после прогрева:
authority 40,732KiB, sticky70,404, full70,140, context57,756,
packed flat40,404. Tracemalloc-visible peak refresh соответственно
1.49MB,21.21MB,39.82MB,27.98MB,1.81MB. Geometry factor/private
planner caches остаются в процессе и не считаются бесплатными.
Процессный high-water и traced allocation измерены независимо, а не
выведены из serialized byte size. Расчёт времени — single BLAS thread,
shared CPU, не абсолютная гарантия.

## Отказы и итоговая независимая перепроверка

61/61 совместных тестов (Gate, strict inventory, complete issuance,
BodyInterface, P6 и новый adapter), плюс последние 13/13 focused
после cache mask-change проверки. Проверены:
- удаление/подмена альтернативного конкурента даже с self-consistent
  page seal; также инкрементальная root qualification;
- скрытая запись Atlas event index до bootstrap, замена index после
  текущей выдачи и между source commit и resume;
- точный replay с тем же epoch+M digest, а также новый epoch с тем
  же M digest и тем же source directory seal;
- pending refusal вследствие реального роста журнала при **прежнем
  combined cap**, затем явное увеличение cap и успешная выдача;
- частичная невалидная транзакция, откат Atlas/journal и сохранение
  старой текущей view; rehashed prior compact page отказывается;
- фактор сохраняется только при той же геометрической структуре,
  изменение маски принуждает новый factor construction.

Независимый final guard replay seed21761 (36 mixed), все четыре режима
182/182 положительных +8/8 отрицательных и 41/41 семантических маршрутов.
Основной timing panel проведён на path-copy версии незадолго до
дополнительной проверки prior integrity; последний независимый replay
и focused tests проверяют эту защиту отдельно. Нет runtime, GPU,
обучения native весов, полного CI или внешней криптографической гарантии.

## Воспроизведение

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m
experiments.knowledge_core_unification.purple_compact_issued_jan01.benchmark`;
`python -m ...purple_compact_issued_jan01.memory_probe MODE` для authority,
sticky, full, full_context, flat; `python -m ...purple_compact_issued_jan01.collect`;
тест `test_adapter`. Raw JSON, baseline full-root, final guard replay,
изолированные memory probes и summary хранятся как обычный текст.

**Вывод:** отдельная compact-sticky производная пригодна для продолжения
исследования локальности распределённой геометрии при строгом source-complete
Gate. Доказанного сквозного преимущества над packed-flat в адресных и
кандидатных операциях нет; сокращения source authority или общего RAM нет.
Не активировать в runtime. Смысл распределённой геометрии проверять отдельно
в композиционных/реляционных задачах, не смешивая это с доказательством
точного источника.
