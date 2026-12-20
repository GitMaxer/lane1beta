# SPEECH-001 — Baseline and causal localization

**Статус:** готово к выдаче Codex. Только baseline/audit, не архитектурное переписывание. Прочитай `SPEECH_MASTER_PLAN.md` (G0, F01–F10). Если локальные AGENTS.md задают более строгие ограничения — соблюдай их.

## Цель

Зафиксировать реальное состояние рабочего Ziwago и получить данные для выбора следующего точечного исправления: ALIF separation, event accumulation или credit assignment. Не запускать длительное обучение. Не менять веса production checkpoint.

## Scope

1. Инвентаризировать root, `git rev-parse HEAD`, `git status --short`, diff (без секретов), Python/Torch/NumPy, CPU/RAM/GPU/VRAM/device, versions, available tokenizer/corpus/checkpoint filenames и hashes (не копировать личные данные). Сверить наличие/версии `core/neuron.py`, `cortex/moe_cortex.py`, `cortex/spiking_language.py`, `learning/surrogate.py`, `organism/flat.py`, `organism/integrated.py`, `evaluation/*`. Проверить, есть ли recovery patch, чем отличается от архива 2026-12-06. Не перезаписывать локальные файлы архивными.
2. Найти фактический live path от query/prefix до logits, и режимы bypass (episodic early return, ngrams, shortlist, non-Mesh). Для каждого зафиксировать file:line, вызов, когда активен, какой сигнал меняет. Proof of Speech должен идти только через authoritative Mesh logits; если нет штатного способа изолировать — report blocker, не обходить проверку. Проверить, что train/eval соответствуют по forward при выключенных updates.
3. Воспроизвести tiny fixture и текущий набор focused tests. Если bundle доступен отдельно, запускать из его root, не смешивать с рабочим деревом. При отсутствии bundle/repro scripts — найти эквивалентные локальные probes либо зафиксировать недостающие файлы. Никаких shim для production данных. Для тестов F08: установить причину каждого failure/error, не исправлять на этом этапе. Если есть все зависимости — отдельно выполнить recovery 4 tests из review archive. Сравнить recovery off/on только если режим уже есть либо в изолированной копии после dry-run/явного opt-in; не применять patch в рабочую ветку автоматически.
4. На реальном checkpoint (если есть совместимый tokenizer и штатный loader) — 12–24 заранее зафиксированных коротких prompts, предпочтительно существующий held-out набор, включая permutations/negation, длинный prefix, повторный запрос. Greedy 1/1, max_tokens=8 для smoke, не более 24 при явной возможности; inference-only, без imprint, без консолидации и скрытых обновлений. Если нет verified held-out, маркировать smoke; не придумывать production checkpoint. Для teacher-forced — фиксированные target IDs и одинаковый candidate set; сохранять состояние перед каждой paired intervention. Не сравнивать разные vocab как одну PPL. Не принуждать вывод на zero logits.
5. Инструментировать только диагностически: event frames, raw zonal counts, final zonal winners, recurrent winners, raw Mesh norm, feature norm, top1/top2 logits margin, target rank/NLL (если есть), stop cause, per-zone/tick margins V−theta_eff, theta_base, offset, Ca/AHP/ATP/g_met, refractory, actual ticks, source masks, eligibility sample tick IDs, chemistry. Не хранить огромные тензоры на production; aggregates + полные trace для 1–2 маленьких cases. Сделать matched-snapshot control twice; проверить rollback weights/dynamic/RNG. Для tiny pause, если уже есть supplied probe — использовать его. Не отключать AHP/ATP в production.
6. Мини-аудит двух формул без патча: (a) меняющийся baseline и ALIF offset: проверить на одном deterministic no-spike step, отдельно constant baseline; записать actual vs independent candidate, знак/единицы/порядок. (b) `F.normalize` Jacobian: на сохранённых real event frames или synthetic nonzero feature tensor сравнить ручную формулу с autograd гладкого decoder (не через spikes). Проверить знаки и eps. Не менять learning rule. Если полноценно недоступно — показать точный участок и blocker. Эти probes не доказывают качество.
7. Измерить latency, RSS, VRAM, ticks и число обновлений, не только время Python скрипта. Checkpoint hash до/после; report runtime data vs learned weights. Не считать статический GPU availability фактом исполнения на GPU.

## Ограничения

- Windows limiter `tools/limited_run.py --ram-pct 55 --cpu-pct 40 --log <log> -- python ...` (точный root/path проверить). Для отдельного bundle: `python source/tools/limited_run.py --ram-pct 55 --cpu-pct 40 --log ... -- python repro/verify_tiny_checkpoint.py`; `python source/tests/test_v19_spiking_language.py` через limiter при model workload. Локальный AGENTS имеет приоритет по ресурсам. Один model run одновременно, без long train/sweep. GPU лимит выбрать по фактической свободной VRAM, остановка при нехватке. Для каждого диагностического запуска установить явный timeout (ориентир 120 s tiny / 300 s production smoke, если limiter не поддерживает — штатный безопасный процесс supervisor; не убивать чужие процессы). Не нарушать RAM cap; если не помещается — blocker.
- Не менять live architecture, tokenizer, checkpoint schema, thresholds, weights, defaults, tests/goldens. Разрешены только маленькие read-only diagnostic scripts и отчёты, отдельный коммит если возможно. Не выполнять git reset/clean/stash без разрешения. Не использовать внешнюю LLM или vector retrieval для тестового ответа. Не скачивать большие модели/корпуса.
- Отчёт даже если результат отрицательный или частичный. Пропущенные токены считаются неуспехом для unconditional score. Coverage и NLL denominator обязательны. Никаких claims «говорит» из tiny fixture.

## Deliverables

Создай `reports/speech/SPEECH-001/` (или согласованное место):

- `REPORT.md`: revision/environment; соответствие F01–F10; карта path; таблица before/after, known failures, blockers, причинные гипотезы, next recommended single patch с file:line; не переписывать Master Plan.
- `manifest.json`: git HEAD/dirty, hashes checkpoint/tokenizer/config/data split, seed, commands, limiter, device, runtime versions, flags, budgets.
- `metrics.jsonl`: `run_id, seed, case_id, condition, prefix_ids, token_position, target_id, emitted_id, candidate_count, scored, nll, rank, zonal_spikes, zonal_winners, recurrent_winners, raw_mesh_norm, feature_norm, logit_margin, ticks, stop_reason, wall_ms, rss_bytes, vram_bytes`; null для отсутствующих измерений, отдельное описание причин. Не записывать приватный текст без необходимости.
- `trace.json` (1–2 tiny cases), `tests.log`, `resources.log`, `commands.txt`, `diff.patch` только если добавлены diagnostics. Для парных сравнений указать same-state restore и exact/approx equality.
- `summary.json`: `status: PASS|PARTIAL|BLOCKED`, `known_failures`, `new_failures`, `coverage`, `unconditional_accuracy`, `conditional_nll`, `n_scored`, `n_attempted`, `no_mesh_event_count`, `rollback_ok`, `recommended_next_task`, `evidence_paths`. PASS означает выполнен baseline, НЕ достигнута speech capability.

## Acceptance

Baseline воспроизводим; хэши production checkpoint не изменены; не возникло новых регрессий от diagnostics; все attempts учтены; path/bypass и F01–F10 сверены; результаты содержат причинные ограничения. Если checkpoint/tokenizer/limiter отсутствуют или ресурсов не хватает, вернуть PARTIAL/BLOCKED, не обходить. После завершения остановиться и передать отчёт архитектору. Следующие G1–G8 не выполнять в этой задаче.
