# Проект интеграции Source Projector Bundle в Orange HDC

Статус: экспериментальная архитектурная спецификация, не production default и не полный чекпоинт цифрового организма. Цель: хранить, пересматривать и извлекать источник-обусловленные проекционные знания с точной арифметикой и проверяемым жизненным циклом. Состояние тела, гиппокампа, динамическая память, RNG, химия, источник фактов и генерация остаются отдельными уровнями.

## 1. Математическая структура

Пусть исходный нативный проектор W0∈R^(516×50257). В проверенных фактических источниках 256 переходных координат ненулевые, вне них исходный проектор нулевой. Представляем B0∈R^(256×50257), точное исходное W0=P(B0) с нулевыми координатами остальных блоков. Общая обученная матрица:

Wshared[:,j] = S[:,j] если j принадлежит Cshared, иначе W0[:,j].

Источник-обусловленная матрица:

Ws[:,j] = Ps[:,j] если j принадлежит Cs, иначе Wshared[:,j].

S и Ps содержат **абсолютные** FP32 значения, а не округляемую сумму дельт. Индексы отсортированы, уникальны; при пересечении Cshared и Cs источник имеет приоритет. Никакой квантованной аппроксимации существующего W. Полная физическая шина признаков f остаётся 516D и вычисляется оригинальным организмом.

Счёт полной лексики:
1. b=f[128:384]·B0.
2. Для изменённых столбцов подготовить строго выровненные 16-канальные блоки исходной FP32 геометрии, включая отдельный EOS-хвост.
3. Подменить только соответствующие ячейки b точным результатом f·Wtile. Избегать формулы b+δ (двойное округление); проверять каждый полный score digest относительно оригинального W.
4. Реальный источник допускается отдельно по текущей source/fact-проверке; геометрическая похожесть/факт исторической записи не разрешают ответ сами по себе.

## 2. Форматы хранения (все независимы от физического состояния)

- Исходная палитра: exact BPE/native encoder source, token inventory, full W SHA, компактные исходные FP32 значения. Декодирование исходной матрицы и полный digest проверены.
- Полный математический credit ledger: только фактически подтверждённые teacher feature bytes, целевой столбец, stock norm budget, параметры реального локального update, pre/post score SHA и фазовые W pins. Восстанавливает матрицы, **не восстанавливает физические уроки**, исторические сообщения или всё состояние владельца.
- Phase snapshots: абсолютные столбцы, логическая цепь parent/child W, XOR byteplane + bounded compression. Быстрая загрузка без вычисления каждого credit, но не полный журнал истории.
- Hybrid: A checkpoint + точный B credit suffix. История до A не восстанавливается из snapshot.
- Внешний manifest pin, точные source/token/initial/phase/report commitments; атомарная публикация без перезаписи, bounded parser; несогласованная пара отказ.

Нельзя заменять полный checkpoint организма одним из этих файлов. Нельзя считать исторический W автоматически актуальными знаниями.

## 3. Жизненный цикл источника и безопасность обучения/чтения

В момент настоящей source-private записи сохраняются текущие идентификатор источника, ревизия, raw digest, independently qualified fact digest. Набор всех зависимостей частной версии канонически фиксируется; одна зависимость отклонена ⇒ весь entangled private snapshot недопустим. Не удалять лишь несколько столбцов в надежде на математическое unlearning без отдельного подтверждения.

На чтении текущая SourceScope и независимый fact permit должны быть действительны до и после вычисления. Реальный native no-credit путь сохраняет cortical_features, last_features, telemetry, decoder_input и последующую Coincidence trace dynamics; только exact score kernel может быть заменён подготовленным блоком. Обязательны тип/архитектура/CPU profile/полная token order, отсутствие pending credit, exact common base/payload pins и восстановление динамического состояния при отказе. Не выдавать hidden teacher score, не перезаписывать результат текстовым ответом.

На записи оставить фактический native teacher/physical credit path; при source-bank приватной записи оригинальная общая матрица неизменна. Новая версия изменённых столбцов публикуется только после подтверждения current permit, quiescent state и exact digest. Если внешний источник/receipt transaction прерван, вернуть прежнюю private bank metadata/columns/dependency generation. Это не глобальный физический rollback вне исходного native контракта.

## 4. Что уже измерено

- HDC174: actual B-source bank 12 уроков, 96 teacher ticks, 81 изменённый столбец 167,832B. B6/6→OFF0/6→ON6/6, common W exact; старый A6→3 сохраняет проблему физического дрейфа.
- HDC195: палитра4,350,115B + credit ledger149,520B =4,499,635B для точного восстановления трёх W, 67 actual update receipts; serialized reconstruction inputs, не полный checkpoint.
- HDC209: incremental snapshot360,500B сверх палитры против149,520B полного ledger; paired восстановление4.27с vs19.56с после загрузки общей палитры.
- HDC211: гибрид231,702B сверх палитры, paired5.10с vs9.26с, B suffix21 scored receipts. История A отсутствует.
- HDC192: actual archived trained 45 full score rows exact, paired direct ready W1.43–1.83× median, logical prepared old+B3 61.21MB vs one dense W103.73MB. Не whole organism.
- HDC197: isolated actual BPE/source/physical local-credit fixture, four consecutive complete native score+SLL/Mesh/chemistry/bank digests exact, guarded read median1.71×; one panel slower, prep5.43s. HDC208 combined source closure and exact no-dense path.
- HDC199: actual historical source closure current other source refused before physical tick when contributing source/fact revoked, unrelated allowed; default strict false.

## 5. Интеграционные шаги и обязательные проверки

1. Review-only independent file format and canonical parser tests. Проверить разные источники и parent/recipient mismatch, дальнейшую exact mathematical recovery, corruption, rehashed malformed data, rollback, cold/RSS.
2. Source-only exact candidate: действительный current receiver, token inventory, source binding, complete historical dependency set и lifecycle в отдельном эксперименте. Не автоматически публиковать historical private W.
3. Full native read-only ON/OFF/ON same acquired owner, одинаковые физические токены и EOS, вся лексика, exact rollback/negative unknown scope. Отдельно измерить полный overhead guards, а не только matvec.
4. Controlled learning: новые знания, старые знания, удержание при неоднократном физическом обучении, held formulations, independent seeds. Source private W alone недостаточен для A retention. Никакой декларации семантического успеха по одной геометрии или first-score.
5. Full scale and target hardware only after functional parity, measure latency/RSS/energy using actual hardware and fixed matched workloads. No hardware simulation claims as metrology.

Review matrix: [REVIEW_CANDIDATES_RU.md](REVIEW_CANDIDATES_RU.md). Code and matching raw experimental artifacts remain in Orange branch, not main.

HDC212 дополнил логические размеры фактическим OS peak RSS в восьми независимых процессах isolated cold W recovery (два повтора каждого, все 3 W SHA ×8 exact). Dense full ledger median781.39 MiB; compact full ledger516.16 MiB (−33.95%); snapshot516.68, hybrid516.59 MiB. Это не RAM целого организма, но уже реальное измерение процесса, а не только размер сериализации. Время под concurrent native workloads варьируется, требуется повтор на целевой платформе. [HDC212_REPORT.md](HDC212_REPORT.md).

При отзыве источника HDC213 показал, что математическое вычитание старых дельт не эквивалентно повторному вычислению update для оставшихся источников (17 изменённых столбцов), даже если в данном archival first-score panel оба метода оставляют current3/3 и historical revoked0/3. Это не доказательство unlearning: исторические физические признаки могли зависеть от отозванного опыта. HDC214 реальный компонент подтверждает более строгий путь: закрыть недопустимое поколение частного банка, на неизменном общем W создать новое пустое поколение с текущим source proof, пройти настоящий локальный teacher credit для оставшегося источника и заново открыть его чтение. Физическое состояние не стирается и не объявляется unlearned. Зависимости нового банка формируются только из новых реальных записей.

HDC215 оптимизирует проверку всех исторических зависимостей без ослабления current: выдаёт exact native fact permits в пределах одного активного SourceScope, на каждом supplier вызывает оригинальный FactSlotRegistry.current (полная проверка evidence, epoch и issued-object). Любая смена epoch внутри окна консервативно прекращает допуск; в следующем окне можно заново подтвердить неизменившиеся зависимости после несвязанного изменения. Все permits обязательно освобождаются. 2.32× paired detached registry acquisition+check на четырёх реальных исторических зависимостях, реальный физический fixture scores/state parity. Не кэш между запросами, не authority из геометрии, не default.
