# D05 — наблюдение → актуальная HKB revision → типизированное доказательное чтение
SYNARCH, detached fixture. Не обучение и не нативный организм. Здесь впервые в лабораторном контуре наблюдение, полученное отдельным моделируемым источником, разрешает **реальное изменение immutable Map через actual author API**, затем новое чтение actual Yellow на той же книге. Это не production issuer, не Page/Event и не право GOA записывать HKB.

## Источники и причинная цепочка
Использованы ранее проверенные C01 pins: Orange G32 ed84b4182e2f52fc4884d1815e2d8735676bdc18, Yellow GY12 b7425802ec61d9bb837085cf85cdb4022ee29adc, actual Ultimate a262b357b862b295c8ecb9396e82ceeb407b2b15 (core SHA256 68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998), D02 Yellow GY31 b7e1315460d3fbab580c2c0bac7b44bd8b3cec73 для exact finite observed count. Проверено 36 C01 source blobs и 6 D02 файлов (core общий, не утверждаем 42 уникальных). Один и тот же actual Ultimate Map object использован GY12/GY31, binding реального read.
Четыре независимых fixture seed27511/27527/27539/27551. Начальные авторитетные строки: seed(q,a), step(a,b). Пропущен step(b,c). Область возможных c явно задана16 именованными кандидатами; независимая истина моделируемого источника выбрана случайно ДО live Orange rank. a,b вне candidate pool. Caller-authored структурные законы reach←seed, next←reach,step, reach←next; не переутверждаем stale fit learned laws.
1. Actual Orange rank_context_product квалифицирует caller candidate set, D01 adapter использует независимо заданный fixture anchor→identity crosswalk; output candidate_only. Никакой записи, proof или authority из рангов.
2. Actual Yellow closure на исходном полном Map имеет только a,b; GY31 typed path count=0; D01 фиксированный путь к c неизвестен.
3. FixtureSensor измеряет конкретный ранее объявленный candidate в порядке Orange. Отдельный fixture owner читает только действующие выданные fixture receipt (case, owner, context, version, scope_version, source, role, subject, candidate), принимает только positive. Negative не превращается в positive факт; pinned Ultimate Map не имеет отрицательной записи данного типа.
4. Единственное новое внешнее наблюдение создаётся actual core.Fact и actual Map.revise(add=...), старый Map остаётся неизменным. GOA не вызывает собственную write authority; это явно моделируемое отдельное author action.
5. Новая версия и scope/law pin выданы для новой книги. Actual Yellow GY12 независимо проверяет closure, выполняется explicit witness expansion с capped32 steps. Actual GY31 count теперь ровно1, D01 fixed positive_witness сверяется по текущим row IDs. Geometry повторно не используется как доказательство; старый chart после revision не проходит binding.

| Seed | позиция положительного кандидата в Orange | sensor calls | до: endpoints/count | после: endpoints/count |
|---|---:|---:|---|---|
| 27511 | 5 | 5 | 2 / 0 | 3 / 1 |
| 27527 | 6 | 6 | 2 / 0 | 3 / 1 |
| 27539 | 16 | 16 | 2 / 0 | 3 / 1 |
| 27551 | 3 | 3 | 2 / 0 | 3 / 1 |

30 фактических вызовов моделируемого порта, 4 actual detached author revisions, ровно одна добавленная строка каждому Map (2→3); 4/4 текущих conditional proof содержат новый fixture observation ID с текущей версией. У каждого actual expanded witness 8 шагов. 4/4 GY31 independently verified counts 0→1. D01 current direct path validates actual positive row witnesses. Rank16 важен: простой budget top5 пропустил бы истинное наблюдение в части случаев. Не утверждаем эффективность Orange как планировщика на этой независимой выборке, не сравнивали с оптимальным active choice: задача D05 — функциональная причинная связь.

## Контроли
- Negative-only matched calls30, тот же исходный Map/version, тот же closure и exact count0. Не доказательство глобального отсутствия, просто не получено положительное observed отношение.
- Тот же положительный fixed sensor, cap до первой положительной позиции:26 calls, ни одной revision, исходные данные сохранены. Cap0 проверен отдельно.
- Подделка context/source/ID/candidate реального receipt, forged negative→positive, неверный generation/scope/subject: owner отказывает, Map неизменен. Старый lease после revision отказывает повторной записи. Fixture issuance authentication — локальная таблица выданных измерений, не криптографическое свидетельство внешнего текущего мира.
- Old actual Yellow GY12 lease, GY31 stale PatternIntent и старый D01 request/chart после revision отказывают. Independent actual old proof verifier: stale_snapshot. 
- Fresh caller pin в постороннем пустом context: actual GY12 возвращает complete unknown, пустые values. Это допустимая open-world семантика, не proof of absence. Поддельный pin с context заменённым без актуальной scope_version отказывается. GY31 неверный scope pin отказывается.
- Cap128 GY12 и cap4 GY31 не выдаёт qualified result; witness и count остаются отдельно. История stale/foreign/refusal сохранена в result.json.

## Фактические бюджеты (каждый случай)
| Стадия | actual work |
|---|---:|
| Orange fixture initial extraction setup | 224 HKB lookups / 224 rows; 2 alignment calls |
| Orange current candidate ranking | 112 HKB lookups / 112 inspected rows |
| GY12 before | 424 logical units, 10 actual Map.lookup, 4 returned rows |
| GY12 after reissue | 464 logical units, 12 actual Map.lookup, 6 returned rows |
| GY31 before / after | 330 / 352 logical units, detailed cost/actual lookups in receipts |
| witness expansion | 8 explicit steps, cap32 |
| external sensor | 5/6/16/3 invocations |
| actual author revision | 1 new fact each, Map2→3 |

GY12 work explicitly includes catalog pin issuance, producer, independent verifier. Every actual proof/count call is single-shot metered and profiled; control calls separate in result.json. D01 path work and rank work logged separately. Source pin file verification, detached author Map rebuild and fixture issuance are outside Yellow logical-work ledger; count author invocations/additions and actual sensor calls separately rather than pretending all stages share one CPU-energy unit. No hardware speed claim.

## Вывод
Контур GOA может предложить направление чтения, внешняя наблюдательная/author система — предоставить новое актуальное знание, и независимый exact typed reader — подтвердить изменение выводимого результата после смены версии. Это практический причинный prototype чтения и обновления на существующих actual pinned contracts, но не end-to-end доказательство нативного восприятия/пластичности и не production source handshake. Большая ценность — отсутствие short-cut от геометрии/старого proof к новой authority. Прежде чем включать в организм, нужна реальная source qualification, native owner/lease wiring, sensor provenance, проверка конфликтов и причинное языковое gain.
 
## Воспроизведение
    OPENBLAS_NUM_THREADS=1 python joint_d05.py
    OPENBLAS_NUM_THREADS=1 python -m unittest -v test_joint_d05
    sha256sum -c SHA256SUMS

4/4 тестов. src depends on sibling joint_c01/operator_lab pinned files. result.json хранит версии Map/scope, status/work/cost, выданные чтения, witness IDs, контроли. Timing of geometry setup varies across runs; no upstream edits or publications.
