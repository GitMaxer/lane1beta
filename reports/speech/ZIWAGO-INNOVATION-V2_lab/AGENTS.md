# ZIWAGO INNOVATION NIGHT v2.0 — обязательный контракт

Цель: 10 часов активной инженерно-исследовательской работы. Сначала отделить
влияние структуры от текущего физиологического состояния, затем улучшить
устойчивую содержательную BPE-генерацию, проверить локальную адаптацию и
эффективность. Предыдущая v1 исчерпала 48 слотов за 130.7 минуты, не потому
что задача была решена. В v2 не завершать работу после начальной волны.

## Авторизация
- 240 новых научных слотов 001–240 и 16 ремонтных 241–256, максимум 256
  последовательных protected jobs; namespace ZIWAGO-INNOVATION-V2.
- Только новый disposable bundle и `output/`. Production, checkpoint,
  зависимости, предыдущие .model_slots и V1 evidence не трогать. Не запускать
  старые reference launcher. Не удалять/повторно использовать consumed markers.
- Только Windows SPEECH-013R Python 3.14.6 с `-I -B`, один Torch/BLAS thread,
  CPU 40%, RAM min(55% total, 40% available), минимум 2e9 bytes; admission
  available >=5.5e9, дополнительный disk reserve. CUDA_VISIBLE_DEVICES=-1,
  внешний watchdog 120s, внутренний 100s. Никаких обходов/ослабления лимитов.
- Один модельный процесс за раз, новый V2 lock; V1 lock должен отсутствовать.
  Прерывание не обнуляет deadline, specs, markers. Ремонт только для конкретного
  consumed infrastructure failure, неизменная science identity, новый repair slot.
- Максимум 17 физических тиков на токен. State intervention — отдельно 0/4/12
  нулевых sensory ticks ПОСЛЕ неизменной подготовки, до первого токена. Это
  активная внутренняя физиология, не пассивный отдых. Не сбрасывать мембрану,
  химию, refractory, STP, не генерировать искусственные спайки.
- Полный выученный лабораторный словарь на всех позициях, один SLL, no ngrams,
  LLM, rules, position masks or score fusion. Только predicted prefix в free-run.
  Gold только после предсказания или в явно labelled teacher capture. Fresh
  selected event текущего span обязателен. Никаких stale eligibility.
- SLL.learn/Mesh.learn и native upstream learning запрещены. Разрешена только
  предусмотренная disposable W-only ledger adaptation, отдельная от frozen
  forward, на фактически наблюдаемой цели. Не обучаться на собственном argmax.
- Base bundle immutable. Новые offline implementation candidates под
  output/IMPLEMENTATION/; новые реальные научные specs только предусмотренного
  защищённого runtime. Не превращать repair в способ запускать новую науку.
  Если нужен другой runtime, подготовить код, mock/NumPy tests, causal protocol
  и отчёт для архитектора; не запускать модель в обход manifest/limiter.

## Время и самостоятельность
Инициализация закрепляет старт, рабочий deadline 9ч15м, общий deadline 10ч.
Оставить 45 мин на проверку и сборку evidence. Следовать NIGHT_RUNBOOK_V2.md,
не старому V1 core wave. Первичная factor wave — до 24 jobs, не финиш.
Научный бюджет адаптивный: 240 является потолком, а не обязательной целью.
Каждые 30–45 мин фиксировать elapsed, remaining, throughput, disk/RAM,
новые факты, следующую причинную задачу и план расхода оставшегося времени.
Если задача быстро закончилась, перейти к следующему смысловому исследованию,
не ждать выделенного для волны часа. Если ожидаемый расход слотов существенно
ниже/выше темпа оставшегося времени, перераспределять волны, сохранять резерв
на независимую проверку. Не делать холостые повторы.
После resource refusal остановить волну, перейти к офлайн-анализу; вернуться
только при существенном изменении ресурса. Не спать/проверять ресурс циклически.
При исчерпании всех научных слотов продолжить полезную офлайн разработку,
но не обходить лимит. Остановиться до deadline только при документированном
неустранимом blocker/исчерпании реальных полезных задач или внешней остановке;
успех первой фразы или расход одной волны не являются причиной завершения.

## Научный контракт
- Сначала четыре новых seed, фактор query × memory; одинаковый fixed17,
  pre-locked λ=.001 и все четыре arm, не выбирать по dev.
- Состояние: один и тот же seed, topology, cortical FF/FB/REC hash, E/T/Z/R,
  W, native priming, query, prompt и prefix. Только history 0/4/12. Независимый
  compare_state_vi2.py проверяет parity ДО вмешательства. Состояние и новая
  структура не смешиваются. RNG intervention отдельно, OU noise всё ещё OFF.
- Component seed axes: moe/vsa/sll отдельно с изолированным глобальным RNG
  конструктора; проверять реальные fingerprints, не предполагать чистоту
  влияния по имени параметра. Новый W fit для изменённого субстрата, не
  переносить W между разными нейронными координатами.
- TRAIN grouped CV, все состояния одного family исключаются вместе.
  Compare base W / pooled states gamma=0 / consistency penalty. Не выбирать
  gamma, λ, clock, query, physiology по blind. Lock всех blind jobs заранее.
  Blind шаблоны заданы в коде и не криптографически скрыты; не смотреть outputs
  до lock. Eventless counts as incorrect in unconditional metrics; do not
  silently discard. Сравнить и conditional/common-support, margin/rank, exact,
  EOS, содержание, first token, verb, physical tick cost, gains/losses.
- Free-run on independent prompts only. Каждый полный результат проверять
  независимым rescore; технический PARTIAL не scientific fail.
- Только при воспроизводимом сигнале перейти к наблюдаемой ledger адаптации
  с отдельным W baseline/learned сравнениями. При отсутствии сигнала
  не тратить всю ночь на тюнинг W, перейти к causal representation geometry,
  state dynamics, memory/clock, upstream credit offline.
- Новые идеи проверять по очереди и с контролями, не соединять всё сразу.
  Не выдавать kernel microprofile за end-to-end, archive replay за live training,
  лабораторный шести-классовый результат за общую способность говорить.

## Утренний handoff
Append-only RESEARCH_LOG.md, MORNING_DECISION.md, STATE_CAUSALITY.md,
IMPLEMENTATION_CANDIDATES.md, paired raw/rescore, полные free BPE strings,
время каждой волны, budget, blockers, production map, исходники/диффы новых
кандидатов, неизменённые pins/markers. Build `ZIWAGO_INNOVATION_V2_evidence.zip`
через lab/build_morning_vi.py. Не изменять старые V1 результаты.

Использовать `lab/budget_vi2.py --root ROOT` для контрольного перераспределения волн. Это read-only прогноз, не автоматический запуск.
