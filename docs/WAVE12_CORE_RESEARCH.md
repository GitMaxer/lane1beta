# Lane 1 — CORE WAVE 12: causal replay, portable checkpoints, physical measurements
25 декабря 2026 • SDO Lab • независимая ветка от Wave 11 bbe53179d58553d16fc7337e8b36f94089f6f3ab. Wave 10 GPU не затронута.

## 1. Цель и границы

Организм должен сохранять не просто веса, а воспроизводимо наблюдаемое состояние. В снимке необходимо различать алгоритмически значимые переменные и производные оптимизационные кэши конкретного процесса. При replay необходимо различать сохранённый эпизод, ассоциативный переход и действительно наблюдённую временную последовательность. При измерении активности необходимо различать спайковый ноль активной зоны и отсутствие наблюдения спящей зоны.

Три независимых исследования (память, производительность, динамика) и реализация в общей ветке. Никакой замены нативного Mesh→SLL и никаких новых GPU запусков.

## 2. Снимок состояния без случайных адресов

Аудит ранее воспроизводимых failures обнаружил реальные process-local identity в derived caches:
- Dendritic branch affinity: key включает id(mask), mask._version, dtype/device; матрица branch affinity вычисляется из mask.
- Episodic dedup: _episode_keys и _episode_keys_owner_id — производный индекс содержимого списка.
- Integrated spatial validation: _spatial_contract_cache содержит Python IDs и ссылки на владельцев геометрии, а _criticality_window_cache — ID монитора и длину окна. Оба уже обозначены в исходнике как производные runtime cache.

Сериализация адресов приводит к несовпадающей идентичности двух физически одинаковых экземпляров и осложняет rollback. Эти шесть полей исключены из переносимых snapshot-атрибутов, при загрузке реальных и legacy snapshots сбрасываются. Веса, маски, физические тики, state, RNG остаются в контракте. Дендритная affinity и индекс replay восстанавливаются лениво, а spatial/criticality validation заново проверяет исходную геометрию. Сохранение старой структуры runtime не означает совместимость хешей разных ревизий: exact source/digest по-прежнему обязателен. Это не переякоривание Wave4/10.

Проверки: восстановление legacy snapshot с намеренно неправильным кэш-тензором; изменение mask; rebuild ключей после restore; две независимые cortex с совпадающими данными и разным физическим identity; awake/nrem chemistry/calcium snapshot parity. Дополнительная находка: _apical_episode_cache в Flat содержит process-local memory stamp; не менялся в этой волне, требует выделенной проверки детерминированного извлечения.

## 3. Причинный SWR без ложных переходов

Wave11: SWR выбирает соседние записи буфера (interleaved old/fresh sample, затем forward или reverse). Такое соседство не доказывает два соседних физических события. Буфер вытесняется; языковая запись может хранить query CA3 address, а не состояние каждого токена. Token position, source family или запись рядом не дают доказательства хронологии.

Новый явный контракт для store_episode(..., chronology=...):
- source_sha256: идентификатор зафиксированной наблюдательной линии; trajectory_id: конкретный run, не семейство датасета.
- step: строго неотрицательное целое; tick: физический tick; previous_tick: None для первого шага, иначе целый предшествующий tick < текущего.
- Явно заявленные шаги валидируются до мутации, дублирующий (source, trajectory, step) отклоняется. Legacy episode остаётся 5/6-element tuple; опциональная chronology — индекс 6, index 5 сохраняется языковым payload либо None. Snapshot хранит provenance и не фантазирует отсутствующий.

SWR transition_policy="provenance_only": обновление CA3 sequence требует совпадения capture source + trajectory, уникальности шага среди resident records, later.step=earlier.step+1, later.previous_tick=earlier.tick. Физические ticks не обязаны быть consecutive, если наблюдавшееся событие включает dwell. Forward и reverse сохраняют истинное направление обновления W[later,earlier]. Карта разрешённых записей и выбранные CA3 векторы фиксируются до callbacks, чтобы callback с вытеснением/перестановкой буфера не мог приписать метаданные другому эпизоду.

Формула: ΔW=0.03·outer(CA3_later, CA3_earlier)/max(1,sum(CA3_later)); диагональ 0; прежний clamp [-1,1]. При неизвестной, несовпадающей, malformed или duplicated provenance не добавляем направленный transition, но исходные cortical_write и language_replay_write/TD decay работают как прежде. Report eligible/accepted/skipped; явное read-only learn=False не обновляет веса. Forward/reverse, source mismatch, trajectory mismatch, gap, incorrect previous tick, malformed old snapshots, duplicate, round-trip и callback-induced buffer mutation проверены. Отсутствие хронологии не означает отсутствия памяти.

По умолчанию остаётся legacy — экспериментальная опция не включена автоматически в living loop. REM recombination независимо может менять w_ca3_seq ассоциативными мостами, поэтому не утверждаем, что матрица целиком стала причинной. Будущий REM-aware protocol обязан разделить наблюдённый и предположительный credit и проверить реальный native recall.

Научные ориентиры: [Mallory et al., Science 2025](https://pubmed.ncbi.nlm.nih.gov/39883781/) — replay имеет многомасштабную организацию, не обычное FIFO; [Associative and predictive hippocampal codes](https://pmc.ncbi.nlm.nih.gov/articles/PMC10894649/) — ассоциации и последовательное предсказание различимы; [Dynamical modulation of hippocampal replay](https://www.nature.com/articles/s41467-025-68042-3) — контекстный механизм адаптации firing-state может менять направление и структуру replay; [STAER, 2026](https://arxiv.org/abs/2601.20870) — temporal alignment в SNN continual learning, исследование классификации, не доказательство языка. Следующая идея — separate experimental prospective replay с маркировкой source="inferred", без смешивания с observed causal transition.

## 4. Реальные измерения зон

Wave11 MR diagnostic был численным прототипом. Теперь ZoneReverberationCapture.record_native_step(core, output) принимает ровно один ZoneEventFrame из непосредственного интегрированного физического шага. Сверяем frame.tick_id с chemistry.tick, contemporaneous phase с MeshChemicalSnapshot, time_ms физического владельца, геометрию [zones,1,population] и raw binary spikes. Не используем language token dwell aggregate. Active zone: count=0 — физический eventless; inactive zone: count=None (не измерено). Reject incompatible owner, repeated/nonmonotonic tick, mismatched source, nonbinary или unexposed contradiction. Сохраняются только целые counts и метаданные, оригинальные тензоры не изменяются.

Diagnose per zone: refuse mixed physiology phase, missing/nonuniform physical ticks, incomplete exposure; потом Wave11 signed MR. Это строгое наблюдение без runtime regulation и без invented global branching estimate на sparse routing. Не считать unknown как pathological или "здорово".

Тесты на реальном source dataclass и отдельный actual tiny integrated native CPU fixture, шесть тиков. Измеренное до/после capture runtime digest одинаковое, spiking counts совпали с native ZoneEventFrame. Не полноценный GPU-scale или доказательство стабильности всех 16 зон; важно, что инструмент не делает лишних тиков и не меняет состояние.

Следующий этап: per-zone contiguous windows при достаточной экспозиции; independent pulse-response, доверительные интервалы/блочный bootstrap, калибровка только на train, отдельная closed-loop ablation перед подключением control. [Wilting & Priesemann MR](https://www.nature.com/articles/s41467-018-04725-4). Критичность не универсальная цель, [task-dependent dynamics](https://www.nature.com/articles/s41467-020-16548-3).

## 5. Аппаратные улучшения без изменения физики

Native MoECortex.step. На CUDA ATP, ADO, f_mod и boolean learning flags часто совместимы по форме/устройству/real dtype. _zone_context_host_values объединяет их в один torch.stack(...).cpu().tolist(), возвращает флаги как Python bool, остальные числа без coercion. Смешанные dtype/device и CPU идут исходным путём. Сохраняется ранняя валидация f_mod, clock ownership и causal chemistry order. Никаких обещаний ускорения до реального CUDA benchmark; четыре потенциальных host read → один для совместимого CUDA пути. CPU fixture проверяет pack численно и типы (float16/bfloat16/float32/float64, signed zero, optional fields), mixed int64 limitations; GPU test skipped если CUDA отсутствует.

Opt-in metabolic режим Integrated: vector host read ATP/ADO/effective вместо 3×Z scalar readings. Не меняем параметры sleep_gains, порядок chemistry, фазу и gating. Mesh chemical snapshot: stack already fresh, detached stack без redundant clone. Existing snapshot and phase/calcium regressions.

Primary hardware research: [Brian2CUDA](https://doi.org/10.3389/fninf.2022.883700), [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html), [Event-driven eligibility propagation 2026](https://iopscience.iop.org/article/10.1088/2634-4386/ae96d1), [Diffusion of neuromodulators for temporal credit assignment 2026 preprint](https://arxiv.org/abs/2603.08949). Последнее перспективно для external surrogate/eligibility alignment, но не основание менять действующую chemistry в текущем seed.

## 6. Верификация

- Из 6 прежних Wave11 failures: 1 реальная проблема process-local snapshot identity исправлена; 2 теста теперь ожидают действующий ранний ValueError вместо устаревшего AssertionError, с прежней проверкой отсутствия мутации; 3 теста legacy synapse формулы расширены на 9 сочетаний DA и explicit Ca plateau. Действующий multiplier 0.6+0.8*calcium не был отражён в старом expected; production synapse rule не менялся.
- Более широкий metabolic тест выявил ещё 4 snapshot identity differences в _spatial_contract_cache — исключили этот производный owner stamp и window cache, без изменения математической динамики.
- Финальный набор: 301 passed, 1 skipped (CUDA недоступна на CPU), ноль failures, 34.46s; точные проверки Wave8 anchor и Wave11 controls включены.
- Новый протокол не предполагает универсальной causal replay memory, не обещает x=0, не заменяет живое правило. Состояние из иных версий должно пройти строгий source-bound slot handoff.
- Текущий эксперимент Wave 10 использует предыдущую версию, не меняется задним числом.
