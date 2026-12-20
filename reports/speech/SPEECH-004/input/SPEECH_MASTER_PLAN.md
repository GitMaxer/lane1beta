# ZIWAGO SPEECH — Predictive Recurrent Neural Organism

**Master Plan 1.0 | 2026-12-06 | Proposed engineering program**

Миссия: речь как результат обучаемой собственной нейронной динамики, а не извлечение готового текста. «Организм» означает непрерывную функциональную модель; не заявление о сознании или биологической жизни.

## 0. Команда и правила разработки

Создатель утверждает фундаментальные решения и бюджеты. ChatGPT проектирует, формулирует проверяемые гипотезы и анализирует отчёты. Codex в локальном репозитории выполняет ограниченные эксперименты и патчи. Синхронизация через коммиты, задания и отчёты; этот чат не управляет локальным Codex автоматически.

Одна задача — один причинный вопрос — один небольшой патч/коммит. До изменения фиксировать ревизию, конфиг, checkpoint, seed, данные и baseline. Изменения experimental opt-in; production default сохраняется до приёмки. Старый checkpoint и пользовательские файлы не перезаписывать. Не уничтожать незакоммиченные правки. Сохранять отрицательные результаты. Не считать технический smoke доказательством языка. Не менять тесты ради зелёного отчёта. Любой новый механизм — только если доказана недостаточность существующего.

### Инварианты

- Единственные рабочие logits: исходный авторитетный Mesh → temporal encoder → projector. Не возвращать vector search как источник ответа; не подменять речь retrieval, n-gram, шаблоном, внешней LLM или конкурирующим head.
- Память и контекст могут изменять вход/апикальное состояние, но не диктуют выходные токены в тесте Proof of Speech. Проверить ранний episodic recall и другие режимы существующего runtime; не утверждать, что все они уже соответствуют контракту.
- Настоящие дискретные спайки в live forward. Суррогатные производные допустимы только в явно изолированном лабораторном эталоне до отдельного решения. Локальное правило с псевдопроизводной — отдельный кандидат, не автоматически разрешённый production путь.
- Не сбрасывать Ca, ATP, V, AHP, порог или химический фон ради токена. Диагностические абляции явно маркировать и откатывать.
- Отдельно проверять физиологию, информативность, языковую способность, стоимость и непрерывность. Контролировать hidden writes, RNG и ветвевую изоляцию.
- Отсутствие событий — не EOS. Если исчерпан бюджет, явное воздержание/статус, а не токен из нулевых logits. Молчание может быть нормальным вне активной задачи.

## 1. Что известно из снимка 2026-12-06

Источник: `Ziwago18_mesh_recovery_agent_20261206.zip`, `README_AGENT_TASK.md`, `EVIDENCE.md`, `source/docs/FLAT_OPTIMIZATION_ROADMAP.md`, `Ziwago18_mesh_recovery_report.md`, `Ziwago18_mesh_recovery_review.zip`. Только синтетический checkpoint, 2 зоны ×32 нейрона, словарь 16. На CPU 3 токена / 18 тиков / 0.424 с без recovery; 8 токенов / 70 тиков / 1.445 с с opt-in recovery. Не доказательство качества речи. Среда локальной диагностики отличалась от Windows/CUDA; pyarrow отсутствовал. Полный checkpoint, корпус, tokenizer assets и текущий Git HEAD не получены.

| ID | Наблюдение / риск | Файл / решение |
|---|---|---|
| F01 | В тихом состоянии raw Mesh ненулевой, но final zonal winners отсутствуют, features/logits нулевые. AHP, ALIF и метаболическое торможение влияют на выход; уникальная причина не установлена. | `core/neuron.py`, `cortex/moe_cortex.py`, `cortex/spiking_language.py`; G1 |
| F02 | `theta_base` меняется до релаксации `theta`. Если baseline меняется на Δb, выражение `(theta_old - theta_base_new)*r` меняет offset на −rΔb даже без спайка. Может быть намеренным coupling; проверить контракт, не объявлять багом без теста. | `core/neuron.py`; G1 |
| F03 | Recovery в приложенном патче — inference-only, последнее окно decoder, доп. бюджет 0..16. | `organism/flat.py`, `organism/integrated.py`; G2 |
| F04 | `learn()` пропускает eventless кадры; перенос ошибки через нормализованный pattern не содержит явного Jacobian F.normalize. Сигнал на часть рекуррентных кадров обнуляется forward mask. | `cortex/spiking_language.py`; G2/G3 |
| F05 | Mesh: 0.85 identity + 0.15 recurrent graph, retention в [0.35,0.92], max с новым zonal winner. Это затухающий автономный контур при нормализованных неотрицательных строках, но другие контуры организма могут поддерживать динамику. | `cortex/moe_cortex.py:CorticalSynapticMesh`; G4 |
| F06 | Surrogate API уже существует, experimental-only, hard step >=0, live pool использует >0 и refractory. Нельзя считать forward автоматически эквивалентным. | `learning/surrogate.py`, `core/neuron.py`; G3 |
| F07 | Вход `compute_stimulus_vec64()` — взвешенная сумма; возможна потеря отношений и порядка. | искать владельца в текущем дереве; G5 |
| F08 | Старый набор: 1 failure, 2 errors из 23 (два контракта/отсутствие GPT2 assets). Recovery тесты 4/4. | `tests/test_v19_spiking_language.py`; G0 |
| F09 | Roadmap: eval backup дорог, GPU путь не доказан, фильтры пар отсекают длинный контекст, lexical grounding не эквивалентен истинности. | `docs/FLAT_OPTIMIZATION_ROADMAP.md`; G0/G6/G8 |
| F10 | Ранний episodic recall может завершать запрос до neural generation. | `organism/flat.py`; G0/G5 |

## 2. Целевая схема

`query/prefix + CA3/VSA cues → корковые ансамбли ↔ обучаемая рекуррентная Mesh → накопление подлинных событий → существующий temporal encoder/projector → token → новый контекст`.

Параллельные регуляторы: физиология (ALIF, Ca/AHP, ATP, E/I, химия), предиктивное обучение состояния, локальные eligibility traces, сон/replay. Ни один не создаёт самостоятельных языковых logits. Отдельный лабораторный probe может декодировать состояние для измерений, но не участвует в live генерации.

## 3. Этапы с воротами приёмки (Gates)

### G0 — Reproducible baseline / инвентаризация

Снять actual HEAD/diff, проверить актуальность F01–F10, восстановить tokenizer assets только из локального известного источника, записать hashes/версии/устройство. Запустить существующий tiny smoke, trace и focused tests с limiter; сравнить patch on/off на одинаковом состоянии. Перепроверить спорные контракты по назначению, не менять их автоматически. На реальном checkpoint — небольшой фиксированный набор 12–24 запросов, teacher-forced и free-run, одинаковые условия, все сбои учтены. Проверить actual logit authority, отключить bypass только штатными параметрами; при отсутствии такого режима зафиксировать блокер. Задание SPEECH-001 отдельно.

Приёмка: воспроизводимые manifest, logs, JSONL, список известных провалов, baseline по ресурсам, отсутствие изменений checkpoint и исходников. При недостающих артефактах — partial/blocker, не подменять синтетикой.

### G1 — Физиологическая стабильность

Проверить пороговый инвариант при изменении baseline без spike. Кандидат: `a_old=theta_old-base_old; a_new=r*a_old+beta*s; theta_new=base_new+a_new` (сохранить реальные ограничения и порядок обновлений после аудита). Тесты при постоянном и движущемся baseline, знаковых offsets, refractory, inactive rehydration, checkpoint/rollback/release. Отдельное решение, нужен ли новый persisted a или эквивалентное вычисление без изменения схемы. Сравнить с текущим coupling; если он нужен, документировать.

Одна переменная за эксперимент: tau homeostasis, ALIF, AHP, ATP — paired snapshots; измерять margins, Ca, g_AHP/g_met, E/I, spike diversity, NLL и качественную траекторию. Не оптимизировать firing rate сам по себе. Release prompt-start проверить на атомарность и смысл отрицательного offset, не расширять reset. Сохранить default until validated.

Приёмка: корректность динамики на микро-тестах; нет NaN/Inf, нарушения диапазонов, утечек/сбросов; event coverage и полезная генерация не ухудшены на matched baseline. Если качество ещё не измеримо — только физиологическая приёмка, не language pass.

### G2 — Unified event accumulation

Единый policy/controller для train/eval/generate, но разные права записи. Использовать текущие `ZoneEventFrame` / `MeshChemicalSnapshot` / tick IDs; накопить все необходимые окна без повторного token onset. Сохранять маску происхождения событий; не нормализовать тихий остаток в искусственный unit feature. Сначала фиксированное окно/ограниченный dwell; затем адаптивная остановка по calibrated confidence / top-k stability, минимальному support, novelty и ресурсному бюджету. Confidence не равна истинности. При смене временного encoder distribution необходимо одинаково обучить и оценить, при несовместимости — версия checkpoint.

На каждом пластическом тике связывать eligibility и химический sample именно с его tick ID; без update на nonplastic ticks, без повторного credit. При исчерпании бюджета — явный failure/abstain, no fake token. Не обновлять language projector по нулям. Ветвевой rollback должен включать accumulator, RNG, chemistry, traces, state, counters.

Приёмка: no duplicate onset/update; одинаковый forward при отключённой пластичности в train/eval; prefix consistency; bounded windows, exhaustion; CPU/GPU/beam/exception round-trip. Уменьшение stop-rate без ухудшения unconditional useful-answer score, NLL на общей scoring support и latency budget.

### G3 — Proof of Trainability / локальная пластичность

1. Frozen-feature sanity: на одних и тех же подлинных features обучить только текущий projector; оценить collision rate, label discrimination и held-out. Контроль majority/unigram, random features, shuffled pairs; probe строго offline.
2. Smooth credit audit: на фиксированной последовательности observed Mesh frames сравнить ручной credit с autograd гладкого decoder. Для `y=z/||z||`, `g_z=(g_y-y*(y·g_y))/||z||` при norm выше eps. Проверить фактический eps, нулевой случай, sign (error=target−p vs gradient), adaptive_avg_pool1d transpose при неравном числе тиков, mean по batch, rate term, encoder/projector updates, clipping/row normalization. Для гладкой части также directional finite differences; не использовать конечные разности hard-spike как «истинный» surrogate gradient.
3. Shadow surrogate reference: использовать существующий `learning/surrogate.py` только с explicit experimental flag, согласовать > vs >=, refractory, reset, химические и event-gate переходы, фактическое состояние. Не заявлять equivalence если упрощённые уравнения; сравнить hard-forward traces. TBPTT на малой сети — лабораторный эталон, не production. Проверить цепь через дискретный winner mask, detach и silent frames: surrogate только порога сам по себе не восстанавливает downstream credit.
4. Local candidate: eligibility recursion `e_ij,t = d s_i,t/d state_i,t · eps_ij,t`, `eps_ij,t = J_local · eps_ij,t-1 + ∂state_i,t/∂w_ij`; `Δw_ij ∝ −Σ_t L_i,t e_ij,t` при gradient sign. Это схема e-prop, конкретные J, learning signal и химические gates вывести для реальной модели. Не дублировать existing basal/apical updates. Отдельный подпороговый candidate/credit только при определённой локальной цели и откате; не фабриковать events/decoder loss. Начать с одной группы весов и небольшого графа, проверить alignment с shadow reference, actual loss change (matched snapshot), память/время.

Proof of Speech: одинаковые данные, начальные состояния, бюджеты и >=3 seeds на приёмке; маленькие 32–64 токена / 2 зоны для overfit 16–32 примеров → 128–256 токенов и 2–4 зоны на композиционном языке. Данные генерируются правилами (не retrieval at inference); group split по структуре/факту/диалогу, unseen combinations, no duplicate leakage. Задачи: copy/order, delayed cue, subject/object, negation, relation composition, autoregressive 3–10 токенов + EOS. Масштабировать примеры 1k → 10k+ только после малых проверок. Использовать существующие `evaluation/gates.py`, `generation_acceptance.py`, `mesh_source_reliability.py`, расширять при необходимости.

Матрица: A current rule; B corrected smooth credit; C shadow BPTT same forward; D local eligibility candidate; E physiology ablation diagnostic (отдельно); F replay/sequence. Замораживать группы весов для локализации. Сравнить matched update/token/tick budget и wallclock. Не запускать всю матрицу сразу.

Предлагаемые первые ворота: overfit teacher-forced token acc ≥95%, free-run exact ≥90% на малом train set; затем held-out exact ≥80% и > простых baselines, no-event ≤5% на активных token opportunities, ≥3 seeds; цели зафиксировать до runs, не подгонять. Неудача reference не доказывает невозможность — проверить optim, capacity, forward support, leakage. Успех на игрушечном языке не означает диалоговую компетентность.

### G4 — Trainable Recurrent NeuroMesh

Только если G3 показывает барьер памяти/преобразования, а не только credit. Сначала causal tests: delayed cue с одинаковым текущим стимулом, counterfactual reset/permute state, recurrent graph freeze/off, time shuffle, matched activity; сравнить исходный identity/graph mix. `shuffled` fixed feature permutation с переобучением не является уничтожением информации: использовать inference-only intervention и независимый random pattern/paired shuffle, отдельно retrained probe.

Кандидат 1: селективный state retention и mixing в существующем sparse graph: `h_t = D_t ⊙ h_{t−1} + B_t ⊙ Φ(W h_{t−1}, z_t)`; ограничивать коэффициенты, выводить их из текущего входа/локальной физиологии; первое испытание — только retention или mixing, не всё вместе. Необходимы контракт bounded state, стабильность/decay, сохранение signs и структурных slots, новая eligibility, per-tick provenance, отсутствие скрытого head. При положительных row-normalized W, без внешнего вклада суммарное состояние baseline затухает; selective retention сам по себе не создаёт мысли. Проверить способность к переходам, а не только хранению. Если внутренние события нужны, реализовать причинный спайковый recurrent feedback в существующие колонки; не разрешать residual как fake evidence. Непрерывное state может быть памятью; решение по-прежнему требует подлинного информативного события. Проверить closed-loop feedback, refractory/E-I/ATP, задержки и отсутствие self-excitation runaway. При необходимости выделить versioned opt-in, не менять checkpoint несовместимо.

Приёмка: улучшение delayed cue / order / composition на held-out при equal compute, causal degradation при вмешательстве в recurrent state без подмены актуального входа, physiological bounds и no-regression. Не увеличивать нейронов до выявления capacity limit.

### G5 — Semantic dynamics и память

Проверить существующие VSA/SDR/CA3, BA44, TDR, prefix, episodic pathways; same-state source ablations из `evaluation/mesh_source_reliability.py`. Контрфакты: один набор слов, поменять роли; paraphrases; negation; последовательности с разной историей. Compare current weighted vec64 vs role binding (сначала одинаковая размерность; измерить collision/separation и NLL/accuracy). Target roles нельзя подавать из gold ответа при inference. Ассоциативная реактивация CA3 → смысловой cue → Mesh; без возврата готового текста. Отдельно доказать, что новые комбинации выражаются не воспроизведением обучающих пар.

Predictive latent learning: после работающего языка — один вспомогательный objective на будущий наблюдаемый latent/event state (stop-gradient target, не future leakage), контроль collapse и usefulness. L = L_language + λp L_pred + λs L_sem + λe C; добавлять по одному objective, λ выбираются на dev; energy penalty только при сохранении coverage, иначе оптимизатор может выбрать молчание. Predictor — обучающий сигнал, не генератор токенов. Planning state/иерархия только если задачам доказан недостаток текущего контекста.

Приёмка: unseen combinations, role swaps и paraphrases, причинные абляции, no retrieved-answer bypass, отсутствие деградации baseline. После этого переход на реальные диалоговые данные.

### G6 — Speech curriculum / реальный язык

Сначала baseline tokenizer (точное соответствие IDs/checkpoint), счётчики фильтров/источников, split по документу/диалогу, проверка leakage. Учебная лестница: токены/последовательности → короткие грамматические фразы → диалоги/объяснения → длинные и многотуровые контексты. Не тренировать на eval. Teacher-forced NLL/perplexity (coverage отдельно), free-run exact на контролируемых задачах, human rubric factual/semantic/syntax/relevance на реальных, repeated loops/EOS/truncation/abstain. Оценивать полезность всех запросов, включая zero-event. Curriculum расширять по gate, не по фиксированному числу эпох. Сравнить с ограниченным вычислительным baseline (например n-gram/RNN только offline, не внутри организма). Если выход в речь отсутствует, остановить scaling и локализовать причину.

### G7 — Continuous organism

Использовать существующие sleep/replay/SCCO/hippocampus; не добавлять независимую память. Разделить fast episodic encoding, slow learning, optional user imprint (default off), read-only eval и explicit consolidation. Проверить сохранение dynamic state через запросы, idle dynamics, interrupted generation/exception, checkpoint/restore, выбранную beam branch, time/RNG. Сравнить no replay vs replay на задачах нового знания и старых навыках. Проверить memory interference, false consolidation, privacy/delete semantics для пользовательского опыта. Время простоя учитывать корректным multirate/analytic evolution, а не обязательным дорогим ticking. Пример цели: relative forgetting ≤5%, no unapproved writes, zero invariant violations. Не утверждать автономную жизнь/сознание.

### G8 — Efficient runtime (профилировать с G0; оптимизировать после доказательства пути)

Ориентир из roadmap — Windows, 16 GB RAM, RTX 1660 Ti 6 GB, проверить реально. Limiter из репозитория (55% RAM/40% CPU), один model job одновременно, отдельные walltime/step/tick limits и GPU memory ceiling, stop on OOM; не обойти ограничители. Не обещать CUDA ускорение на неизвестном runtime. Измерить profiler hotspots: eval backup, snapshot/rollback, CPU↔GPU transfer, sparse scatter/gather, sync `.item()`, tokenizer, journal. Проверить write guards перед заменой disk rollback; запрет mmap до отдельной Windows приёмки; CPU reference vs GPU kernel, FP32 physiology сначала, mixed precision только после spike timing/error acceptance. Sparse graph/event kernels только если профиль доказывает выгоду. Multirate для медленной динамики с error-bound/trace comparisons. Метрики wallclock/token, tokens/s train, RSS/VRAM, ticks/accepted token, spike/synaptic ops. ATP — proxy, не реальные joules; энергия в J только при измерении и указанном методе.

## 4. Общий протокол оценки

До/после: один checkpoint/seed/inputs/candidate set, одинаковый decoding, одинаковые бюджеты либо две отдельные кривые quality-cost. Для baseline/new сообщить train/dev/test dataset hashes, seed, versions, device, timing, commit, flags. Все attempts (включая failure). Coverage = scored target positions / all attempted target positions. Conditional NLL/PPL только на scored positions с указанием denominator; paired NLL на общей support; unconditional token accuracy/answer success, пропуски считаются неуспехом; не скрывать отсутствие logits нулевым NLL. При ограниченном candidate set — не сравнивать PPL с full-vocab. Доверительные интервалы или paired deltas и raw n. Для маленького smoke не заявлять статистическую силу. EOS отделить от no-event, max_tokens, sleep, exception, timeout. Проверить результаты при 3+ seeds до архитектурной приёмки.

Долгосрочные ориентиры (не обещания): no-event <1% в активных задачах, ≥95% на согласованной контролируемой suite, forgetting <5%, 0 нарушений инвариантов. Реальный язык оценивается отдельно; цель по compute выбирается по baseline. Бюджет обучения зависит от measured throughput и масштаба, без гарантий сроков/человеческого уровня.

## 5. Технологии и границы переноса

- Bellec et al., e-prop (2020): https://doi.org/10.1038/s41467-020-17236-y — temporal eligibility / learning signal. Не готовая формула для биофизического Ziwago.
- Neftci et al., surrogate gradients (2019): https://arxiv.org/abs/1901.09948 — псевдопроизводные hard spikes; reference и локальный кандидат.
- SpikeGPT (2023): https://arxiv.org/abs/2302.13939 — доказательство возможности спайкового autoregressive LM, но другая архитектура/обучение/масштаб.
- NeuronSpark (2026, preprint): https://arxiv.org/abs/2603.16148 — selective state space dynamics; кандидат для G4, не готовая замена организма.
- SpikingLM (ICML 2026): https://proceedings.mlr.press/v306/liang26ae.html — методы борьбы с inactive neurons / gradient degradation; проверять применимость, не переносить reported energy savings.

Не импортировать технологии ради названия. FORCE/RLS можно оставить необязательным малым trajectory baseline, если e-prop/BPTT не локализуют проблему; не внедрять в live. Не вводить Transformer/SSM language head поверх Mesh.

## 6. Передача работ

Первое задание: `SPEECH_001_CODEX.md`. После результата — решение по G0 и одно следующее задание (G1 ALIF micro-test или G3 smooth credit audit в зависимости от trace). Не начинать G4/G5 до trainability evidence. Каждому follow-up присваивать ID `SPEECH-002` и т.д.; вести `DECISIONS.md` с гипотезой, ссылкой на отчёт, принятым решением и rollback. Если архив устарел — local HEAD authoritative, сопоставить diff, не переносить файлы целиком.
