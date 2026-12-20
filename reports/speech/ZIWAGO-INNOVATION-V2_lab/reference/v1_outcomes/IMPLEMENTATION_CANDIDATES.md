# Lab-only implementation candidates и порядок интеграции

Ни один кандидат из этого файла не внесён в production. SHA ниже связывают кандидаты с точными исходниками лаборатории и использованными fit-heads.

## Кандидат A — сохранение лексики и порядка перед CA3/Mesh

**Исходники:** `lab/ordered_context.py` (SHA-256 `a44b8d3e9f9fcc2fee4283ee9245aa9cfb2678cf3ba556c21ad34795a86b7a93`); альтернатива для коротких слов — `reference/s025/query025.py` (SHA-256 `787befc54d427376b91fca3100206dd3fe3d64b869b84c3052e9549b7d2b2fb4`).

`ordered_context.bind()` строит 64D позиционно-связанный код как сумму реальных BPE-векторов после фиксированного label-free signed permutation. `ordered_residual` добавляет единичный ordered cue к единичному native CA3 cue и снова нормирует. Native retrieval/priming остаётся вызванным ровно один раз; токен ID не выбирает роль, позиционный output-mask отсутствует. `query025.prepare_query()` — отдельный лексический residual на сбалансированном среднем векторов всех BPE-поверхностей; он не меняет CA3 внутренности и не читает target.

**Сигнал:** в архивной S025-проверке lexical residual поднял first-token accuracy 2/16 → 5/16, но exact generation осталась 0/16. В новой paired проверке ordered-residual + memory-only было 3/8 exact против 1/8 у ordered-only + memory-only; выигрыш пришёл только с seed 20263905 (3/4 против 0/4), а на seed 20263904 кандидат уступил (0/4 против 1/4). Это основание оставить вариант для репликации, не для production.

## Кандидат B — bounded readout traces от реальных событий

**Исходник:** `lab/structured_memory.py` (SHA-256 `9e2cd0186c430d4ae139b03a0253aec96f78a456a611fca509d18938d71ccb1b`). `SpikeMemory` формирует 516D-вектор из текущего растра и fast/slow traces; `memory_only` использует fast, slow и состояние до текущего span. Память batch=1, ограничена последовательностью и representation-version, проверяет непрерывные tick ID и onset, запрещает ненулевой вектор без свежего выбранного зонального события, имеет snapshot/restore. Она не читает target/labels и не меняет Mesh dynamics/eligibility.

В слотах 045–048 подача этого вектора в тот же SLL `w_projector` плюс выбранный query дала 3/8 exact / 5/8 first-token для ordered-residual и 1/8 / 3/8 для matched ordered-only. У последнего seed было 3/4 точных, у первого — 0/4. Это наиболее перспективный runtime-кандидат с ночи, но результата недостаточно для включения.

## Кандидат C — безопасное локальное обучение и provenance

**Исходники:** `lab/local_plasticity.py`, `lab/margin_guard.py`, `lab/causal_credit.py`, `lab/causal_edges.py`, `lab/event_ledger.py`, `lab/ledger_sll_adapter.py`, `lab/replay_policy.py`. В защищённой сессии проверен только математический VJP-контракт: max absolute Torch/NumPy error `4.3021142204224816e-16` на spans 1/2/4/7/17 (slot 032, synthetic VJP only). `SLL.learn()` и `Mesh.learn()` не вызывались; живая языковая адаптация и автономное самообучение не подтверждены.

**Гейт интеграции:** сохранять событие только для реального fresh span; связывать target, предшествующий физический tick, representation ID и W hash/version; транзакционно отклонять дубликат/неверный tick; учить только по наблюдённой цели. Не обучать на выбранном моделью токене. Не включать этот слой, пока frozen generation не повторится на новых seed.

## Кандидат D — вычислительная оптимизация

**Исходники:** `lab/sparse_compute.py`, `lab/direct_readout.py`, `lab/dispatch_policy.py`, `lab/profile_kernels.py`, `lab/packed_frames.py`. Slot 031 дал точное численное совпадение MoE-кандидатов с native, но native был быстрее для всех проверенных форм 2×32, 2×64 и 8×512; этот путь не внедрять. Для SLL direct-pool медианный time ratio относительно native составил 0.881 overall, 0.938 при словаре 6 и 0.832 при 4096; для 6-классового словаря ускорение мало, а worst-p95 ratio достиг 1.490. Это kernel microprofile, не полная генерационная latency. Оставить оптимизацию словаря 4096 как необязательную, пока не выполнен полный-route benchmark.

## Следующий решающий эксперимент перед production

На четырёх новых seed и новом семействе шаблонов выполнить предварительно зафиксированный факторный контроль `query ∈ {ordered_only, ordered_residual}` × `readout view ∈ {raster, memory_only}`. На каждом seed — независимый train-only grouped CV и одна замороженная голова на каждый arm; полный output vocabulary, одна SLL-голова, одинаковый физический dwell, без target-derived features, positional masks, дополнительного логитного источника и teacher forcing при свободном выводе. Отдельно оценить first-token, verb, exact, EOS, свежий event coverage, первый ошибочный токен и его target rank. Blind-выборку зафиксировать до любого просмотра.

**Критерий продвижения:** преимущество кандидата должно быть положительным на каждом новом seed по первому смысловому токену и не ухудшать exact/verb aggregate; иначе разложить эффект на query и memory и не интегрировать комбинацию. После этого отдельно провести обычный языковой набор с новыми предложениями и контроль на неизвестном вопросе. Лишь затем разрешать небольшой W-only Event Ledger эксперимент.
