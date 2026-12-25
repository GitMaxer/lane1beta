# Lane 1 — CORE WAVE 11: stable life, faithful training, efficient execution
25 декабря 2026 • SDO Lab • независимая ветка от Wave 8, 496a426228a1eb070c0383d7b2f9b9faa4f004cf.

## Резюме и границы

Цель: не превратить организм в обычную языковую модель и не перенести обучение внутрь дорогого живого контура. Нужна физически согласованная система с внешним тренером, наблюдаемой динамикой и обратимой реинтеграцией. Четыре независимых направления исследования: ускорение, рекуррентная стабильность, память/пластичность, язык. Wave 10 GPU закрыт от изменений; его результаты применять только после фактического завершения. Эта волна не обновляет веса организма, не запускает GPU и не объявляет SOTA.

Реализовано:
- Векторизация winner-gated eligibility NeuroMesh в native kernel, без изменения формулы и порядка умножений; проверка bitwise.
- Исправление жизненного цикла ключей replay-эпизодов и ссылок DHT, с сохранением двух независимых ёмкостей.
- Строгий наблюдательный MR-диагностический модуль для динамики, **не контроллер**.
- Экспериментальная геометрия входных временных следов и диагностирование конфликтов контекстных cues, **не подключено к живому языковому контуру**.

## 1. Исполнение: минимизируем не FLOPs на бумаге, а стоимость тика

### Реализованное изменение

CorticalSynapticMesh.integrate прежде выполнял Python-цикл по зонам для формирования eligibility. Для каждого ребра (z,p,k) сохраняем прежнее условие, что итоговый победитель в целевом нейроне действительно исходная зона z, а не recurrence или silence:

E[z,p,k] = mean_b( clamp(S[z,b,p],0,1) * 1{final_source[b,target[z,p,k]]=z} * W[z,p,k] ).

Новый батч реализует ровно эту формулу; перед mean layout [zone,batch,population,edge] непрерывен, как у прежнего stack. Не трогаем scatter_add, порядок зон, chemistry, выигрыш рекуррентной ветки, decay и пластику. Никакого усреднения временных тиков. Проверка 128 последовательных вызовов integrate, периодически learn, точные события, веса, eligibility, state, telemetry.

Изолированный CPU-оператор: torch 2.6.0 CPU, 2 threads, Z=16,P=1024,K=4, 90% нулей, 10 чередующихся повторов по 30 вызовов, 4 прогрева. Основной замер batch=1: 1.1981→0.5271 ms (2.27×), batch=8: 4.1829→2.4896 ms (1.68×), Δ=0 точно. Независимый повтор дал 2.70× и 1.61×. **Не** полный runtime speedup, **не** GPU измерение. Внутренний BlockSparse32x32Connector уже правильно материализует pre/post offsets; добавлена проверка асимметричных весов и duplicate tile (3+5=8), без ненужной правки.

Воспроизводимость: tools/benchmark_wave11_mesh_eligibility.py, tests/test_wave11_mesh_eligibility.py.

### Roadmap kernel-level

1. Сократить синхронизации: MoECortex.step получает ATP/ADO/f_mod/learning с нескольких отдельных device→host вызовов. Объединять только одновременно доступные поля; позднюю ошибку или гейт нельзя читать раньше физически.
2. Активные контакты: GenesisSynapse.drive сейчас вычисляет полный effective weight до sparse отбора. Исследовать gather-first для редких активных входов, сохранив порядок (w_slow+w_fast)*mask*u_syn. При provenance capture/borrow_drive_weight прежний полный путь обязателен. Проверить stale cache, маски, частичное обновление, пустой слой, float32 и устройства.
3. CUDA Graph — лишь для локальных блоков со стабильными формами и буферами. Целый цикл динамичен: маршрутизация, RNG, химия, tick-specific feedback. Сохранить математику, измерить CPU/GPU crossover на B=1/8, разных activity density и режимах learning/capture.
4. Аппаратные цели: T4 не использовать для 2:4 structured sparsity (Ampere+; не менять маски для удобства GPU). На Hopper/Blackwell сравнивать фактическую плотность и overhead. На FPGA/NIR выносить только доказанно эквивалентные подсистемы, с контрактом tick/units/state, а не весь организм разом.
5. Ассоциативный scan для аналитических интервалов между событиями: композиция a,b при x'=a*x+b; (a2,b2)∘(a1,b1)=(a2*a1,a2*b1+b2). Clamp, reset, переключение химии и событие являются границами применимости. Проверить не только состояние, но и спайки/порядок.

Научные ориентиры: [SparseProp](https://arxiv.org/abs/2312.17216) использует событийную симуляцию для определённых integrate-and-fire моделей; её O(log N) на событие нельзя приписать Lane1 с многокомпартментными нейронами. [Bullet Trains, ICML 2026](https://arxiv.org/abs/2603.13283) демонстрирует параллельный scan для конкретной hard-reset динамики; перспективно для внешней аналитической тренировки, не доказательство точности на физике Lane1. [Brian2CUDA](https://doi.org/10.3389/fninf.2022.883700), [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html), [cuSPARSE](https://developer.nvidia.com/cuSPARSE). [YANA, 2026](https://arxiv.org/abs/2604.03432) — открытый FPGA/NIR путь для событийных топологий, применимость к Lane1 требует трансляции химии и локального learning. [Event-driven eligibility propagation, 2026](https://iopscience.iop.org/article/10.1088/2634-4386/ae96d1) — исследовать точные/приближённые разреженные eligibility-обновления в NEST (аннотация, не гарантируем совместимость).

## 2. Устойчивость: сначала измерять, потом регулировать

Аудит column._update_local_activity_statistics: local_sigma является эвристикой из абсолютных ковариаций, двух клампированных отношений [0.86,1.08] и activity tone [0.935,1.052]. Поэтому instant sigma находится в [0.905,1.0632] и типовые аварийные пороги 0.7/1.2 недостижимы после установления; source уже сообщает unreachable. Нельзя лечить это умножением gain или переименованием показателя в фактическое branching ratio. Compatibility push_local_columns используется только тестами на рассматриваемой ревизии. Existing CriticalityMonitor.push_zones имеет более прямой MR путь, но его готовность и частичные наблюдения требуют строгой квалификации.

Реализован standalone core/reverberation_diagnostics.py. Из фактической активности a_t на равномерном физическом tick clock оцениваются **signed** r_k = Cov(a_t,a_{t+k})/Var(a_t); модель r_k=A*m^k, A свободная положительная амплитуда (при наблюдении части сети амплитуда меняется). Нелинейный fit использует все предзаданные лаги, а не отбрасывает отрицательные остатки. m в (0,1) соответствует стабильной релаксации, τ=-Δt/log(m). Отдельно readiness, причина отказа, число наблюдений, r², signed slopes; отсутствие экспозиции, пропуск tick, недостаток выборки, тишина, грубая нестационарность, осцилляция и низкая информативность не подменяются значением target. Это эвристически строгий observational fit, не причинная оценка критичности и не формальный тест stationarity.

Следующий шаг: использовать ZoneEventFrame.tick_id/active_zone_ids/spikes_by_zone, агрегировать физические наблюдения и маску экспозиции, не подставлять нуль за спящую колонку. Отдельно проверить стимулированный импульс и затухание; calibrated diagnostic vs independent pulse-response. HomeostaticController уже владеет actuator-ами. Не добавлять конкурирующий governor по умолчанию. При подтверждённой проблемы тестировать быстрый ограниченный negative feedback только в gain lane, например g_{t+1}=clip(g_t exp(-ηe_t),g_min,g_max), где e_t измеримая ошибка активной зоны относительно коридора, с hysteresis, dwell и freeze на неизвестном сигнале. Медленная пластичность регулируется отдельно. Ни одного автоматического изменения старых весов этим модулем.

Источники: [Wilting & Priesemann MR](https://www.nature.com/articles/s41467-018-04725-4); [fast rate detector](https://doi.org/10.1371/journal.pcbi.1003330); [multiple compensatory timescales](https://pmc.ncbi.nlm.nih.gov/articles/PMC5247595/); [criticality task dependence](https://www.nature.com/articles/s41467-020-16548-3). Недавнее [astrocyte-gated multi-timescale plasticity, Jan 2026](https://doi.org/10.3389/fnins.2025.1768235) даёт гипотезу исследования локальных метапластических gate; Lane1 уже имеет Astrocyte, tiled_glia и chemistry, поэтому сначала измерить конкуренцию механизмов. [Self-normalizing STDP, 2026](https://doi.org/10.1016/j.neucom.2026.133419) годится как внешний comparator или ограниченный experimental slot, не смена живого правила без манифеста.

## 3. Память: не путать буфер, долговременный индекс и истинную последовательность

Реализовано: store_episode записывал ключ в _episode_keys, но вытеснял запись из episodes и episode_epochs без удаления ключа. Такой ключ блокировал повторное изучение уже отсутствующего эпизода; особенно при неязыковом добавлении после restore/replacement. Теперь cache пересобирается при замене списка независимо от типа записи и удаляется только если больше нет такого resident ключа. DHT ёмкость независима (порядка 9600 против 512 replay): вытеснение replay не должно удалять долгоживущий индекс. Если сам DHT вытеснил ссылку, удаляем dangling ID из payload, но не удаляем опыт. Тесты: duplicate resident remains blocked, evicted key relearn, epochs align, list replacement, DHT independent capacity and stale link. Это локальная инвариантность, не доказательство полноценной ретенции.

Следующая научно-инженерная проблема: SWR выбирает соседние записи в буфере, а затем кредитует directed CA3 transitions. Соседи после сортировки/вытеснения могут принадлежать разным диалогам и семантическим семьям. Нужен контракт trajectory_id + step_index + physical_tick; разрешать последовательную credit только для истинно соседних событий одной линии. Legacy без provenance может replay отдельных элементов, но не должен порождать причинный transition. DHT/PPR semantic association не эквивалентна causal chronology; сохранить различие. Сначала миграционные и контрольные тесты, потом поведение по умолчанию.

Защита старого знания при внешнем обучении: CCL уже реализован. Собирать фактические presynaptic активации из train-only старых эпизодов для всех 16×3 FF/FB/REC путей. Из их матрицы U=top-rank SVD строить защиту BΔ=0, где B использует effective release и старые чувствительные направления. Совместное условие AΔ=d (целевой coarse update) плюс native mask, box и веса стоимости. Если невыполнимо, уменьшить шаг или заморозить путь; никогда не заполнять отсутствующие данные нулями. Точная линейная защита не доказывает нелинейную ретенцию: тестировать old per-case loss/correctness после живых тиков.

Научные ориентиры: [HOP ICLR 2024](https://arxiv.org/abs/2402.11984), [Compressed latent replay](https://arxiv.org/abs/2407.03111), [Corticohippocampal hybrid, 2025](https://www.nature.com/articles/s41467-025-56405-9). Последняя работа демонстрирует идею complementary learning на своих задачах, не является доказательством native language. [PS-SNN, 2026](https://www.nature.com/articles/s41598-026-42970-6) показывает class-incremental разделение паттернов и расширение, но менять топологию живого seed означает новую версию организма и новый slot contract. Не делать скрытно.

## 4. Язык: причинный порядок до декодера

flat.compute_stimulus_vec64 использует 64D weighted sum векторов, для content words 3.5*(1+0.15*pos/N), а для fixed function words 0.25. При обмене двух одинаково взвешенных token-vectors сумма совпадает; для content swap разность пропорциональна только небольшой positional slope. Это структурная потеря порядка **в данном pooled представлении**, не доказательство совпадения полного native query: текстовый parser и последующие cues могут восстановить информацию.

Реализован cognition/language/order_trace.py, opt-in чистая функция:
- s_k(t)=exp(-1/τ_k)*s_k(t-1)+(1-exp(-1/τ_k))*v_t, τ=(4,16,64) токена, фиксированная ортогональная знаковая перестановка P_k.
- q'=norm-preserving(q/||q|| + α mean(P_k normalize(s_k))), α∈[0,.5]. Поскольку норма residual ≤1, малый bounded residual не отменяет полностью исходную единичную query. α=0 возвращает исходный тензор без изменений.
- Маска padding исключает лишние transitions; источник и параметры оператора закрепляются SHA; не предполагаем инъективности. Тесты order/role reversal, swap стоп-слов, padding, norm, finite validation; cue geometry pairwise cosine и cancellation = ||Σc_j||/Σ||c_j||. Никакого дополнительного декодера, никаких target labels.

Не включать до парного экспериментального контроля! Нужен тест paired minimal prompts и raw generation на exact anchor, сравнить pooled vectors, prepared query, role extraction, native readout shape/positions, cosine, contrastive margin, raw cross entropy, rank, repetition, EOS, event coverage. Внешний F1 uses causal_afferents: усреднённая сумма префикса, а native Flat сначала получает ACh-weighted query и добавляет несколько неоднородных cues, так что tokenizer parity не означает trajectory parity. Именно это mismatch может объяснить хороший surrogate loss при слабой native generation. Следующая волна: F0 реальные frozen captures, F1 anchored train-only calibration, F2 опциональное causal trace alignment; одинаковый operator digest и текст между fit/native, иначе обманчивое сравнение.

Для борьбы с повторением оптимизировать вне организма, не запрещать токены posthoc. Unlikelihood U=-log(1-p_c) только у независимо подтверждённого нежелательного продолжения c, исключая все acceptable next-token варианты и уместные повторения. Градиент для одиночного c: p_c/(1-p_c)*(1[i=c]-p_i); chunked full vocab, stable log1mexp и tangent retraction. Отдельный коэффициент, train-only self-generated prefix и corrective target; не смешивать learned answer в input. Применимость проверяется на независимой свободной генерации, не одной perplexity.

Научные ориентиры: [SpikingSSMs](https://arxiv.org/abs/2408.14909) для последовательностей, [SpikeGPT](https://openreview.net/pdf?id=gcf1anBL9e), [NeuronSpark 2026](https://arxiv.org/abs/2603.16148) — selective state-space SNN с большим pretrain budget; улучшения kernels/нормализации/адаптивных t вдохновляют, но масштаб и цель иные. [Unlikelihood](https://arxiv.org/abs/1908.04319), [GKD](https://arxiv.org/abs/2306.13649), [GatedDeltaNet](https://arxiv.org/abs/2412.06464). Нативный Mesh→SLL остаётся единственным источником output logits.

## 5. Следующий порядок экспериментов

1. Завершить Wave 10, сохранить raw logs, физический tick/slot attribution, реальную генерацию. Не подгонять гиперпараметры на reserve Wave9.
2. Зафиксировать baseline Wave11, провести полноценную CPU/GPU trace parity, warmup-stability и all-zone provenance. Отдельно замерить фактический runtime/tick и tokens/s в равном режиме.
3. Добавить verified physical-time trajectory metadata для SWR и native capture профили per-zone; exact reserve не раскрывать тренеру.
4. F1 / F0 / raw-vs-annotated order controls и native response CCL; короткий fit, сравнение четырех изолированных вариантов. Слабый перенос → исправление fidelity, не немедленное увеличение корпуса/шагов.
5. Лишь после успешной нативной атрибуции: x-тест на заранее утвержденном окне, chemistry_gain_only, одинаковые контрольные случаи до/после, per-request cost, проверка знания старого/нового. Stable suffix: отсутствие пропусков zone, калиброванные нормы и firing corridor, задержка до устойчивого качества; если не достигнуто x цензурировано, не x=0.
6. Массовая тренировка 2M→10M→30M→100M только по решению после данных. Цель не большая цифра в логе, а отношение compute to usable native quality.

## Проверка и ограничения

CPU tests: 204 passed, 6 failed; те же 6 baseline failures подтверждены отдельным запуском на неизменном Wave8. Новый тестовый набор включает 128 mesh tick+learning parity, две регрессии памяти, MR и order/cue geometry tests. Broad suite выявил шесть старых тестов в test_v20_cortical_clock.py, которые воспроизводятся на неизменном Wave8 (validation snapshots сравнивают instance identity, legacy expected weight formula differs). Не маскируем их и не меняем unrelated legacy поведение. Выделенные CPU тесты не являются доказательством GPU bitwise parity. Никакие пользовательские датасеты, секреты, private checkpoints или веса не включены в изменения.
