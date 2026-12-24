# V2_HANDOFF — состояние frontier-реализации Ziwago v2.0 (2026-11-19)

Бриф для модели, параллельно реализующей полную v2.0 из `docs/Ziwagov2.docx`.
Каждое число — с источником (файл + поле/строка или прямое измерение). Отрицательные результаты показаны прямо.

## 1. Артефакты спецификации
- Оригинал: [docs/Ziwagov2.docx](Ziwagov2.docx) (DOCX/ZIP), SHA-256 `b138ce7a9e47e15b61ddf4e241ec200611dc1f112fcb893ebbc22a36e8d80556` (проверен 17.11). Не редактировать.
- Читаемая экстракция: [docs/Ziwagov2_text.md](Ziwagov2_text.md) (476 строк, python-docx 1.2.0, 8 таблиц → markdown, формулы — Unicode verbatim, OMML нет). Номера формул (14-5), (16-1) и таблиц — собственные номера спеки.
- **Табл. 16-1 (text.md:346-376) — единственный источник численных констант.** Отклонение = новая версия протокола (§16, v1.0 §11–§12).
- Полностью задано спекой: размерности (табл. 11-1, text.md:225-250), T_manual(v2.0) 10×9 (табл. 13-1, text.md:285-296), порядок обновления 7 шагов (10.1), граничный сброс (10.4), формулы 12-1…16-1, счётчики (§16 text.md:378), матрица B0–B6/A1–A8/C1–C10 (§17).

## 2. Измеренная база v1.x (UD EWT 2000, N_mem=41811, manual/A, teacher_forcing, noise=0, γ=10, 3 seeds)
Источник: `D:/Ziwago18-storage/v1_spec/baseline_ud2000_results.json` (v1.0) и `…_v101_results.json` (v1.0.1), поле `aggregates→statistics.metrics` (bootstrap 10000, seed 2025).
| метрика | v1.0 | v1.0.1 (IDF) | delta |
|---|---|---|---|
| Acc_w | 0.0824 | 0.0400 | −0.0424 |
| Acc_r | 0.3785 | 0.3824 | +0.0039 |
| Acc_c | 0.4310 | 0.3974 | −0.0336 |
| Acc_b | 0.9824 | 0.9067 | −0.0757 |
| Acc_joint | 0.0297 | 0.0227 | −0.0070 |
| missing_eos_rate | 0.565 | 0.6608 | +0.096 |
| Checkpoint A | 0/9 | 0/9 | — |
| missing_eos fail | 138/144 | 143/144 | — |
- v1.0.1 — честный отрицательный результат: IDF ломает NONE/OTHER-коллапс, но ухудшает w/c/b/joint. `eos_block_no_predicate` mean 71.7 → 193.0 (те же JSON, `diagnostics.*`).
- v1.0.2 (EOS-vote gate, лог-масштаб): smoke 20 test docs (`D:/Ziwago18-storage/smoke_v102b.log`): Acc_w 0.0450, Acc_b 0.9640, Acc_joint 0.0240; gate penalized 201, flip_w 9, flip_b 35. **Полная сетка 144 записи идёт** → `…_v102_results.json` (на момент брифа status=running, 102/144). Сравнение: `D:/Ziwago18-storage/compare_v100_v101_v102.py`.
- IDF-веса границ (`…_v101_results.json`, `memory_preflight.idf.b`): BOUNDARY 5.870, EOS 3.040, NONE 0.0519 → IDF форсирует EOS/BOUNDARY против NONE, отсюда регресс Acc_b.

## 3. Защищённые файлы и изоляция (критично)
- **Параллельный актор владеет organism-файлами** (`ziwago/organism/flat.py`, `integrated.py`, `ziwago_assistant.py`, `moe_cortex.py`, `next16_core.py`, `synapse.py`, чекпоинты v18/v19). Не редактировать, не импортировать в v2-код.
- Мастер-чекпоинт неприкосновенен: SHA `cb97c869…592e0` (AGENTS.md §6). Оригинал `C:\Users\yarma\Desktop\Ziwago18original` — только чтение.
- `ziwago/v1_spec/` и его ассеты (`config_v1.0.yaml`, `t_manual_v1.0.csv`+sha, `valency_v1.0.yaml`+sha) заморожены; сетка v1.0.2 пиннит `source_sha256` при старте — правка во время прогона аннулирует его.
- Кэш корпуса `annotated_ud2000.json` SHA `a8232689…fe6ba` (docs/expected_hashes.md) — не перепарсить, `--require-cache`.
- **Рекомендация: новый пакет `ziwago/v2_spec/`** (зеркало v1_spec: decoder/memory/metrics/state + assets), тест `test_no_organism_imports` (образец tests/test_v1_spec_baseline.py). v1_spec переиспользовать импортом только на чтение либо копией; не править.

## 4. Переиспользуемая инфраструктура (проверено, 165/165 тестов)
- `scripts/setup_data.py` — пайплайн кэша UD (Stanza), adapter-hash drift acceptance (`hit_adapter_hash_drift`).
- `ziwago/v1_spec/metrics.py` — `aggregate_seeds`, bootstrap 10000/seed 2025, collision-протокол (τ_eq<τ_diff, separation), calibrate/checkpoint.
- `scripts/run_v1_spec_baseline.py` — скелет раннера: `SEEDS,NOISES,BASELINES=(42,43,44),(0,.1,.3),("A","B","C","pos_idx")` (строка 30), `frozen_fingerprint` (ndarrays+table+valency+training_updates), `top3_examples`, отчётные поля.
- `ziwago/v1_spec/memory.py` — frozen `Retrieval(indices,similarities,scores,prediction,tokens)`, neighbor_cache (IDF/gate-независим), tie-break «меньший индекс».
- `tools/limited_run.py` — Job Object RAM/CPU cap; запуск тяжёлого ТОЛЬКО через него, длинные — отсоединённо `Start-Process -WindowStyle Hidden` (~40 мин kill иначе). `PYTHONIOENCODING=utf-8`. Артефакты на `D:/Ziwago18-storage/`.

## 5. Измеренные ловушки (не переоткрывать)
1. **Масштаб голосов — главная.** v1.0 голоса = сырые Σexp(γ·s)·idf (~1e5–1e6). Формулы v2.0 (14-5)/(16-1) — в пространстве **log p**. Прямой аддитивный штраф −3.0 к сырому счёту = no-op: измерено 0/74 flips (`D:/Ziwago18-storage/probe_v102_scale2.log`, S_w(EOS) median 309676). Эквивалент: `S(EOS) *= exp(−3.0·frac)` (лог-аддитивно). Решение владельца: лог-масштаб. **В v2.0 сначала нормировать p_E (15-1, Z_E) и взять log, потом добавлять β-члены (16-1).** Иначе β_EOS=8/β_state=8 тоже утонут в сыром масштабе.
2. **START-коллапс ключа A.** Ключ A = Norm(P·[onehot(r); local]) без h/a; на START local=0 → бит-идентичный ключ для всех документов → top-3 pos0 The 695289.72 / Two 550991.80 / Al 414414.75 одинаков во всех 5 probe-доках (`smoke_v102b.log:14`). В v2.0 z_t включает h_pool/f_t/ℓ_t (12-7), **но на t=0 документа h=0, ℓ=0, p=0** → z_0 может остаться вырожденным. Проверить f_0 (onehot(act_{−1})) — конвенция не задана спекой; зафиксировать в config.
3. **TF predicate — gold-driven.** В teacher_forcing предикат берётся из gold, поэтому word-штрафы не лечат `no_predicate` в TF; gate меняет только Acc_b/Acc_joint/diagnostics (предсказание из кода decoder.py, проверяется сравнением сеток). Autonomous расходится через b-vote EOS→BOUNDARY reset.
4. **T_manual v1.0 тотальна (72 клетки)** → ограничительные маски = новые приоры, не «исправление». v2.0 табл. 13-1 (90 клеток) тоже тотальна; POP в ручной таблице недостижим (text.md:282) — вложенность закрывает только trained-голова.
5. **valency fallback расходится.** v1.0: required=[SUBJ], eos_states=[BOUNDARY,PRED,OBJ], allows_eos_after=true (`assets/valency_v1.0.yaml`). v2.0: SUBJ 1.0 + PRED 1.0, eos_states=[BOUNDARY], eos_after=false (табл. 14-1, text.md:322). На UD большинство предикатов вне таблицы → fallback ужесточает EOS; маркировать и анализировать отдельно (text.md:314).
6. **Seeds расхождение.** Табл. 16-1 v2.0: {1,2,3} со ссылкой «v1.0 §15», но PROTOCOL_V1.0.md:813 и раннер: {42,43,44}. Для честного сравнения B4/B6 против хранённых v1.x агрегатов — либо re-run v1-базовых на {1,2,3}, либо задокументировать отклонение как новую версию. Noise: v1.x {0,.1,.3} vs v2.0 §17.3 {0,.05,.10,.20,.30}.
7. **n_r сатурация.** (14-3): c_norm=1−exp(−0.4)≈0.33; одно использование роли даёт (1−0.67)/0.33≈1.0 → n_r=1, σ((1−0.5)/0.15)≈0.966. Fallback [SUBJ,PRED] оба заполнены → V_soft≈0.933, штраф β_EOS(V_soft−1)≈−0.54 (мягкий). Роль не заполнена → V_soft≈0.034, штраф≈−7.7 (exp≈4.5e-4, сильный но мягкий). Это ожидаемый масштаб (16-1) в log-пространстве.

## 6. Ассеты v2: материализуемые vs требующие решения
- Материализуемо прямо из спеки (+checksum SHA-256): `t_manual_v2.0.csv` (табл. 13-1), `config_v2.0.yaml` (табл. 16-1), `markers_v2.0.csv` (COMP: that/which/who/whom/whose + SCONJ/WDT/IN, text.md:216), 7 ортонормальных ρ_r∈R256 (seed), λ init: α=logit((0.8−0.7)/0.25)≈−0.405 (12-4).
- Требует генерации из gold-парсинга train: `stack_labels_v2.0.csv` (act*: PUSH на COMP, POP на закрытии, иначе SWAP; text.md:280), записи банка E rec_t с top(r*),p*,act* (10-2).
- **Зафиксировано реализацией `.2`:** кадры хранят собственные предикат, заполненные роли и свидетельства; `State.advance()` разрешает POP при готовности текущего дочернего кадра без требования запятой; веса YAML масштабируют центрированное свидетельство внутри сигмоиды `V_soft` (`ziwago/v2_spec/state.py`, `assets/valency_v2.0.yaml`). Жёсткая граница на ненулевой глубине по-прежнему не сбрасывает стек и регистрируется `invalid_boundary_reset`.
- **Требуют отдельного протокольного решения:** начальная конвенция `f_0/act_{−1}` и полнота перечня глагольных valency-правил. Сейчас новые неописанные глаголы используют fallback из YAML; все числовые роли в таблице проверяются при загрузке.
- `valency_v2.0.yaml` веса v_r∈(0,1] входят в `V_soft` как произведение σ по required; код трактует вес как множитель центрированного свидетельства внутри аргумента sigmoid (14-4). Optional-роли в произведение не входят.

## 7. Зависимости (проверено 17.11)
- Есть: NumPy 2.5.1, Torch 2.14.1+cu130 (Gumbel/e-prop/FF), Stanza 1.8.2, PyYAML, python-docx, pytest.
- **Нет: faiss** (IVFPQ §15.1), **scipy**. Установка faiss — только с согласия владельца. Гейт recall@32≥0.98 (15.1) + §18.1 огр.4: при N_mem=41811 сублинейного выигрыша нет → **точный индекс (A8) легитимный дефолт**, IVFPQ — отдельная ветка. FFT для HRR (4-1) — numpy/torch, scipy не нужен.
- Детерминизм IVF: шорт-лист сортировать по (сходство, индекс) (§18.3), иначе недетерминизм параллельного редуцирования.

## 8. Ресурсные правила (AGENTS.md §5)
RAM 15.9 ГБ (свободно ~5.5–5.8), 8 физ/16 лог ядер, GTX 1660 Ti 6 ГБ. Тяжёлое — `tools/limited_run.py --ram-pct 55 --cpu-pct 50`; пик v1.0.1 4.99 ГБ (cap 5.98), v1.0.2 cap 5.44. Не запускать тяжёлый прогон + pytest одновременно. VRAM/RAM/CPU ≤85%. Отсоединённый запуск для >40 мин. Логи `--log` APPENDS → свежие имена.

## 9. Критерии приёма v2.0 (§17.3, text.md:419-421)
Bootstrap 10000, 95% CI: (i) τ_eq<τ_diff на минимальных парах; (ii) joint на C3–C6 строго > max(B4,B5,B6), CI не пересекаются; (iii) C1–C2/C7–C10 не хуже −1 п.п., a_empty_fallback ≤ v1.0, stack_overflow <1% шагов C4–C5, recall@32≥0.98. Нарушение (iii) → атомарный откат фронта на v1.0-вариант (A3/A4). T_manual(v2.0) на C1–C10 — блокер до обученных ветвей. Жёсткий −∞ только для структурных ограничений стека (13-4) + ablation A4; beam/sampling/post-hoc repair запрещены.

## 10. Изменения логического ядра `.2` (2026-11-18)
- `Decoder.step()` ранжирует слова и выбирает метаданные условно по тому же слову из совместно поддержанной эпизодической записи; недоподдержанные кандидаты отклоняются. Отчёт содержит `joint_support_rejections` и поддержку выбранного кортежа (`decoder.py`, `memory.py`).
- Ключ памяти добавляет сжатый родительский контекст поверх 64-мерного пула; размер ключа остаётся 146 на входе проектора и 128 на выходе (`state.py`, `config.py`).
- Отдельный I1 проверяет POP на `slept` в «The dog that barked slept.» без запятой; runner публикует PUSH/POP, глубину стека и наличие возможности POP на цели, а также `implicit_pop_counter`. Бенчмарк не входит в C1–C10 и не считается приёмочным.
- Перед полной матрицей запускается ограниченный sanity sweep с `--modes autonomous`, тремя seed'ами и выбранными условиями; единица отчёта `missing_eos_rate` — доля документов, у которых последним предсказанием не был EOS. Полная матрица разрешается только при устойчивом снижении на sanity точках.

## 11. Результат sanity sweep (2026-11-18)
Источник: `D:/Ziwago18-storage/v1_spec/v2_sanity_implicit_joint_parent_20261118.json`; это sweep версии `.2`; запуск и лимиты: соответствующий `.run.log`. Параметры: `full/A1/A2/A4/A8`, trained, autonomous, seeds 1/2/3, train/dev/test = 300/100/100, одна эпоха, exact index, max_steps=32; 15/15 test-клеток завершены, 165 записей, RAM peak 1.35 ГБ при cap 4.40 ГБ, длительность 31.4 мин. `source_verification=passed`; acceptance намеренно `not_evaluated`.

| Условие | seed 1 | seed 2 | seed 3 | EOS_F1 seeds 1/2/3 |
|---|---:|---:|---:|---:|
| full | 1.00 | 1.00 | 1.00 | 0 / 0 / 0 |
| A1 | 1.00 | 1.00 | 0.86 | 0 / 0 / 0.23 |
| A2 | 1.00 | 1.00 | 1.00 | 0 / 0 / 0 |
| A4 | 1.00 | 1.00 | 1.00 | 0 / 0 / 0 |
| A8 | 1.00 | 1.00 | 1.00 | 0 / 0 / 0 |

Значения — `records[dataset=cached_test].evaluation.documents_without_eos_rate` и `evaluation.EOS_F1` в JSON; это 100 автономных документов на клетку. Full не улучшился ни на одном seed. A1/3 — единственное снижение, и оно не повторилось на seeds 1/2; критерия для полной матрицы нет, поэтому её не запускали.

I1 во всех 15 клетках: `implicit_pop_counter=0`, целевой токен `slept` имеет глубину 0 и действие SWAP, ни одного предсказанного PUSH до него. Следовательно, модель не открыла вложенный кадр и у неё не возникло возможности проверить POP; это отрицательный результат входа в стек, не свидетельство отказа разрешённого POP. Trace расположен в `implicit_closure_probe_results[].evaluation.traces[0]`. Добавленная после sweep отчётная схема runner отдельно выводит `target_stack_depth` и `target_pop_opportunity` для новых запусков.

## 12. Изменение EOS в `.3` (2026-11-18)
Sweep `.2` показал, что при принятой верхнеуровневой hard boundary soft-штраф `β_EOS·(V_soft−1)` и пороговый veto закрывают EOS даже на единственном `boundary_pending` шаге. В `.3` soft-штраф снимается только на этом одном шаге; EOS по-прежнему требует пустого стека и согласованной boundary-метки. A4 hard EOS сохраняет требование полной валентности. Новые диагностические поля: `boundary_eos_override` (кандидат доступен при снятом штрафе) и `boundary_eos_override_used` (этим путём выбран EOS). Непустой стек и EOS с низким покрытием до hard boundary остаются заблокированы.

## 13. Проверка `.3` и развязка POP от валентности (2026-11-18)
Источник пилота `.3`: `D:/Ziwago18-storage/v1_spec/v2_sanity_eos_boundary_implementation3_20261118.json` (параметры и лимиты — рядом в `.run.log`). При full/trained/autonomous, seeds 1/2/3, 300 train, 100 test, 3 эпохи и `max_steps=32`, `documents_without_eos_rate=0.26` на всех трёх seed, `EOS_F1=0.82`, `boundary_eos_override_used=74`, `budget_exhausted=26`. A4 при тех же параметрах: missing EOS 0.67/1.00/0.68 и EOS F1 0.48/0/0.47. Это пилот, acceptance не оценивался.

I1 дал частичное, но отрицательное свидетельство POP: для full seeds 1/2 стек доходил до целевой позиции `slept` на глубине 1 (PUSH на позиции 2), но действие было SWAP; seed 3 не открыл стек. В trace seed 1 у дочернего `bark` `V_soft=0.00119 < theta_v=0.5`, из-за чего старая проверка повторно блокировала POP, несмотря на отсутствие пунктуационного ограничения. Поэтому `.4` разделяет структурное закрытие от валентности: POP допустим при `p>0` и наличии предиката в дочернем кадре; `V_soft` остаётся EOS-проверкой. Пустой кадр без предиката, underflow, невозможный PUSH и EOS при непустом стеке остаются структурно ограничены.

Пилот `.4` (`D:/Ziwago18-storage/v1_spec/v2_pop_pilot_implementation4_20261118.json`) завершился для full/trained/autonomous, seeds 1/2/3, 300 train, 1 dev/test, 3 эпохи, exact, `max_steps=32`; 33 записи, acceptance не оценивался. I1: seeds 1/2 открыли стек, но на `slept` предсказали SWAP; seed 3 не открыл стек. Разрешённые POP в sampled train rollout выросли до 10/23/34, `implicit_pop` в обучении — 3/3/9. Проверка action logits для seed 1: на I1 `P(POP)=0.0026`, `P(SWAP)=0.9934`; причина — дисбаланс редкой action-метки.

## 14. Обучение редких stack actions `.5` (2026-11-18)
Локальная CE action-головы получает квадратнокорневые inverse-frequency веса, вычисленные только по gold-действиям train: `w_a ∝ sqrt(N/(K·n_a))`, нормировка даёт средний вес 1. State-head loss не взвешивается. Отчёт публикует `gold_action_counts` и `action_class_weights`; вес применяется только к локальному action-loss. Цель — повысить обучаемость PUSH/POP при частом SWAP без принудительного правила закрытия клаузы. Результаты `.5–.8` и фактический I1 приведены в следующих разделах; полная матрица до устойчивого I1-результата не запускалась.

## 15. `.6–.7`: контекст действия и результат обучения (2026-11-18)
Чтобы action-голова различала вложенный кадр и родительский, в `.6–.7` признак `phi` расширили с 200 до 212 компонент: добавили one-hot роль сохранённого родительского кадра и два бита наличия предиката в текущем/родительском кадрах. В `.7–.8` gold action-loss обучался на причинно воспроизведённых префиксах из train-разметки. Диагностика `.8` выявила утечку этого gold-префикса в обучающий вход; `.9` отменяет её и обучает обе головы на одном живом sampled `phi` (см. §17).

Пилот `.7`, 3 эпохи: `D:/Ziwago18-storage/v2_pop_pilot_implementation7_20261118.json`; full/trained/autonomous, 300 train, seeds 1/2/3, `max_steps=32`; 33 записи, источник проверен, acceptance `not_evaluated`. I1 во всех seed: стек depth 1 на `slept`, но действие SWAP. Train rollout принял 201/218/223 POP, `implicit_pop` 128/129/143.

Пилот `.7`, 10 эпох: `D:/Ziwago18-storage/v2_pop_pilot_implementation7_epochs10_20261118.json`; те же 3 seed и autonomous I1, 282.5 секунд, 33 записи, `source_verification=passed`, acceptance `not_evaluated`. На всех трёх seed стек был открыт на целевой позиции, но действие осталось SWAP. Train rollout принял 777/804/800 POP и 449/466/483 implicit POP. Увеличение эпох заметно увеличило число действий в train rollout, но не исправило I1. Вывод: классовая балансировка и teacher-prefix пока не решают перенос action-head на retrieval-префикс; требуется анализ разрыва ролей/концептов памяти и train-state, либо иной диагностический путь. Полная матрица не запускалась.

Проверки после `.7`: `tests/test_v2_state.py`, `test_v2_memory.py`, `test_v2_model.py`, `test_v2_experiments.py`, `test_v2_acceptance_contract.py` и точечный EOS override test — 299 passed; 13.70 с, peak 1.69 ГБ при ограничении 2.79 ГБ (`D:/Ziwago18-storage/v2_implementation7_final_core_suite_20261118.log`).

Контроль `tests/test_v2_diagnostics.py` после `.7`: 541 passed, 14 failed, 25.80 с, peak 1.63 ГБ при cap 2.64 ГБ (`D:/Ziwago18-storage/v2_implementation7_diagnostics_suite_20261118.log`). Failures находятся в исторических расширенных probes, которые проверяют прежние поведение границы/POP или маргинальную EOS-метаинформацию: `test_v208_complete_replay_matches_tf_predecessor_reset_on_nested_hard_pop`; oracle/context-word state replay; 4 варианта `test_context_eos_boost...`; 3 `test_v203_*`; `test_dynamics_tiny_full_runner...`; terminal no-candidate; и два metadata-policy теста. Основной пакетный набор из 299 тестов проходит, но эти 14 диагностических контрактов требуют миграции к joint tuple, `.3` boundary EOS и `.4` POP. Они не были скрыты/пропущены и остаются проверяемым долгом перед следующей широкой интеграционной итерацией.

## 16. Поверхностный контекст для action-head `.8` (2026-11-18)
`.7` показал разрыв между gold-концептной историей и живым retrieval-префиксом: I1 всё ещё выбирал SWAP на `slept`, хотя target-frame был доступен. В `.8` в `phi_t` добавлен `s_t` — 64-мерная нормированная сумма embedding трёх уже потреблённых поверхностей с весами `[0.25, 0.5, 1.0]`. Этот канал не читает role/concept/head/deprel и не меняет память-кей или его размер 146. `gold_action_features` обновляет те же поверхности в том же порядке и очищает их после принятой верхнеуровневой hard boundary. Новая размерность автомата `d_phi=276`; версия чекпоинта отдельная.

Для `.8` проведены трёхseedовый I1-пилот и обновлённый core suite; результаты ниже. Эти измерения не дают переносить прежние `.7` выводы на новую размерность.

Результаты `.8`: 3 эпохи (`D:/Ziwago18-storage/v2_pop_pilot_implementation8_20261118.json`) — I1 POP на целевой позиции у seed 1; seeds 2/3 SWAP, при этом все 3 имели открытую глубину 1. Train `implicit_pop`=141/128/133. 10 эпох (`D:/Ziwago18-storage/v2_pop_pilot_implementation8_epochs10_20261118.json`, 309.2 с) — ни одного I1 POP; seeds 1/2/3 SWAP при depth 1, train `implicit_pop`=497/468/474. Оба отчёта: 33 записи, `source_verification=passed`, `acceptance=not_evaluated`; 10 эпох ухудшили I1 относительно seed1/3 эпох и не исправили два других seed.

Текущий `.8` core suite: 299 passed в 14.55 с, peak 1.69 ГБ / cap 2.93 ГБ (`D:/Ziwago18-storage/v2_implementation8_core_suite_20261118b.log`). Полный `test_v2_diagnostics.py`: 541 passed, 14 failed в 27.93 с, peak 1.64 ГБ / cap 2.39 ГБ (`D:/Ziwago18-storage/v2_implementation8_diagnostics_suite_20261118.log`); те же 14 расширенных диагностических тестов, перечисленные выше, остаются несовместимы с изменениями joint/EOS/POP.

## 17. Согласование префикса и честный free-run `.9` (2026-11-19)

### Что обнаружил разбор `phi`
Измерение `.8` (`D:/Ziwago18-storage/v2_prefix_drift_diagnostic_20261119.json`) показало, что текущая роль, стек, роль родителя и predicate flags совпадали, но `role_event_history` gold-action features и живой TF `phi` расходились: L2=1.0, cosine=0. Gold surface-сегмент и живой сегмент расходились на L2=0.22957, cosine=0.97365: `State.advance()` добавлял текущий токен до вызова action-head, тогда как gold-prefix helper вычислял признаки до его потребления. В autonomous траектории к позиции целевого `slept` генерировался другой токен, то есть raw-позиция не была выровненным I1 наблюдением.

### Исправление в `.9`
`Automaton.fit()` больше не обучает action-head на отдельном gold-prefix replay: обе головы получают один и тот же `hidden = ReLU(W1 @ phi_t)` из живого sampled rollout; dependency-derived gold role/action остаются только целями loss. `State.advance()` теперь добавляет поверхность текущего токена после выбора действия. Это выравнивает время признака, не меняя архитектуру: `phi=276`, retrieval key input=146. `gold_action_features()` оставлен только как диагностический replay-helper и не вызывается при обучении. Регрессионный тест сравнивает surface-сегмент action `phi` до и после потребления токена (`tests/test_v2_state.py`).

Повторный односидовый захват `.9` (`D:/Ziwago18-storage/v2_prefix_drift_diagnostic_implementation9_20261119.json`) подтверждает временную правку: на TF позиции 4 surface gold-helper и live `phi` совпадают (L2=0, cosine=1). Их `role_event_history` по-прежнему расходится (L2=1, cosine=0), но helper больше не используется для обучения. В live TF→autonomous на позиции 4 признаки действительно разошлись: current role L2=1.3039/cosine=0.1499; input class L2=1.3411/cosine=0.1007; stack L2=1.4142/cosine=0.5; event history L2=0.7290/cosine=0.7343; parent role L2=1/cosine=0; surface L2=1.2888/cosine=0.1695. Autonomous токен на этой позиции — `then` (MOD), depth=0, `P(POP)=0.00839`, `P(SWAP)=0.98750`; это подтверждает существенный trajectory drift, а не сбой порядка добавления текущей поверхности.

Пространства 276 и 146 — разные и не связаны напрямую: action-head использует `phi` для выбора действия перехода; он не формирует retrieval key и не меняет логиты выбора текущего слова. Применённый POP/PUSH может изменить следующий стек и тем самым следующие ключи retrieval.

### Исправление I1 измерителя
Runner раньше запускал отдельный I1 только в teacher forcing, даже если corpus-клетки были autonomous; autonomous corpus-клетки могли ещё и использовать oracle boundary. Теперь I1 сохраняется в паре режимов: TF с gold boundary и autonomous с `oracle_boundary=false`. В free-run `target_pop_hit` требует одновременно POP, доступную вложенную рамку и совпадение с целевой поверхностью `slept`; POP на другой сгенерированный токен не считается успехом. Проверка harness включена в `tests/test_v2_experiments.py`.

### Результат `.9`
Целевой прогон (`D:/Ziwago18-storage/v2_pop_pilot_implementation9_autonomous_20261119.json`, запуск `D:/Ziwago18-storage/v2_pop_pilot_implementation9_autonomous_20261119.run.log`) завершён: full/trained, exact, seed 1/2/3, 300 train, 1 dev/test, 3 эпохи, max_steps=32, autonomous, без gold boundary; 33 запрошенных corpus/fixture клетки завершены, acceptance `not_evaluated`, source verification `passed`. Внешний limiter: 2.4 мин, пик 1.19 ГБ при лимите 4.77 ГБ.

Результат отрицательный для автономного I1: TF target `slept` был POP у 1/3 seed (глубина 1 у всех трёх); free-run не достиг выровненной цели ни в одном seed. На сырой позиции цели generated surfaces были `then`, `Indian`, `Shaikh`, стек имел глубину 0, POP opportunity отсутствовала. Train sampled-rollout `implicit_pop`=131/137/153. На отдельном cached test из одного документа на seed `missing_eos_rate`=1.0 во всех трёх seed, `EOS_F1`=0, каждый run остановился по бюджету 32 шага. Это короткая диагностическая выборка, не acceptance.

Для сравнения, первый exploratory `.9` запуск без `--punctuation-boundary` сообщил `missing_eos_rate=0` на том же размере test; он использовал oracle boundary и потому не является честным free-run измерением. В корректном прогоне `missing_eos_rate` не снизился и составил 1.0 на всех seed; условие для полной матрицы не выполнено.

### Классификация POP/EOS тестов после `.9`
Шесть POP/EOS блокеров исправлены в диагностическом наборе и повторно прошли: nested replay fixture теперь действительно содержит предикат в закрываемом кадре; четыре EOS-context проверки утверждают структурный tuple gate, а не предполагают, что decoder обязательно посещал EOS-кортеж; depth-1 terminal probe проверяет veto при открытом стеке. Добавлен отдельный тест, который подаёт decoder согласованный EOS-кортеж и непосредственно подтверждает его отклонение при недопустимом состоянии. Источник: `D:/Ziwago18-storage/v2_impl9_pop_eos_blockers_20261119b.log`, 9 passed. Terminal decoder — отдельный probe из `scripts/diagnose_v2_spec.py`, а не путь production `Decoder.run()`, поэтому этот probe сам по себе не объясняет free-run missing EOS.

Полный v2 набор после `.10` (`D:/Ziwago18-storage/v2_impl10_core_diagnostics_after_fix_20261119.log`): **852 passed, 8 failed** за 36.20 с, пик 1.82 ГБ при cap 4.01 ГБ. Один дополнительный регресс тестового API от первого прогона (`State.advance(..., None, None, None)`) исправлен; повторный прогон уже чисто отделяет те же восемь старых диагностических контрактов:

| Группа | Тесты | Наблюдаемое расхождение |
|---|---|---|
| Совместный decoder tuple | `test_oracle_consumes_gold_concept_after_prediction_without_query_leak`; `test_context_word_intervention_has_a_real_choice_effect_without_changing_tf_state`; два `test_metadata_policy_changes_only_selected_auxiliary_fields_after_eos_gate` | Текущие ожидания привязаны к независимым маргинальным полям или неизменной trajectory. Decoder выбирает условно согласованные поля для слова, поэтому вмешательство в слово может менять tuple и следующий state. |
| V203 / dynamics | три `test_v203_*`; `test_dynamics_tiny_full_runner_fits_only_train_and_keeps_eos_shadow_only` | Контракты предполагают прежнее поведение EOS-only Markov support и идентичную trajectory. Требуется отдельное обновление спецификации тестов; эти отказы не входят в шесть POP/EOS блокеров. |

Эти восемь отказов остаются открытыми контрактами к разбору. Шесть POP/EOS блокеров зелёные; новый запуск полной матрицы всё равно не разрешён результатом пилота ниже.

## 18. Oracle Start и scheduled sampling `.10` (2026-11-19)

### Oracle Start
Отчёт: `D:/Ziwago18-storage/v2_oracle_start_implementation9_20261119.json`; успешный запуск: `D:/Ziwago18-storage/v2_oracle_start_implementation9_20261119_retry.log`. Проверка использовала три seed, I1, 300 train-документов, exact retrieval и `oracle_boundary=false`; на первом шаге подставлялась только поверхность `The`, без gold role/concept/head/deprel.

`The` встречается в train 38 раз и стоит пятым в начальном global top-5 за `Al/PROPN`, `[/PUNCT`, `DPA/PROPN`, `Two/NUM`. В fixture gold role/action первого `The` — `SUBJ/SWAP`; при surface-only oracle модель выдала `PRED/SWAP`: action совпал, role нет. Траектория не восстановилась ни на одном seed: следующий retrieval ушёл к `MoI/PROPN`, `third/ADJ`, `cells/NOUN`, `police/NOUN`, `Commission/PROPN` — без ожидаемого `dog` и без глаголов. Следующим словом стало `more`; до `slept` не дошёл ни один seed. Значит, ошибка не ограничивается первой лексической выдачей: даже правильная первая поверхность при неверном role создаёт неправильный контекст.

### Scheduled sampling
В `.10` добавлен opt-in `scheduled_sampling_rate` (по умолчанию 0). После одной gold-input warmup-эпохи декодер заменяет входные поверхности на предсказанные с заданной вероятностью; gold role/action остаются целями loss. Bootstrap-память строится только из train документов с gold replay. EOS, синтетическая граница, отсутствие кандидата и несовпадающий candidate явно откатываются к gold surface и считаются в отчёте. Перед следующей эпохой обученные головы синхронизируются с декодером. Это эксперимент обучения, не изменение default режима и не интеграция в SNN.

Пилот: `D:/Ziwago18-storage/v2_scheduled_sampling_10pct_implementation10_20261119.json`, лог limiter `D:/Ziwago18-storage/v2_scheduled_sampling_10pct_implementation10_20261119.run.log`. Параметры: full/trained, seeds 1/2/3, 300 train, 1 dev/test, 3 эпохи, exact, max_steps=32, rate=0.1, teacher-forcing и автономная оценка без gold boundary. Runner завершил 66 оценочных записей, acceptance `not_evaluated`; 175.4 с, пик 1.70 ГБ при cap 3.92 ГБ.

| Seed | Decoder attempts | Принятые predicted inputs | Fallback | Фактическая доля | I1 autonomous на целевой позиции | Cached-test `missing_eos` / `EOS_F1` |
|---:|---:|---:|---:|---|---|---|
| 1 | 1384 | 1282 | 102 | 9.23% | `then`, depth 0, SWAP, POP нет | 0 / 0; EOS преждевременный |
| 2 | 1426 | 1316 | 110 | 9.43% | `Indian`, depth 0, SWAP, POP нет | 1 / 0; бюджет исчерпан |
| 3 | 1367 | 1270 | 97 | 8.98% | `Shaikh`, depth 0, SWAP, POP нет | 0 / 0; EOS после целевой длины |

Это не устойчивое улучшение: I1 не спасён ни в одном seed; у всех автономных целевых позиций нет вложенного кадра, поэтому целевой POP даже не проверяется. На том же срезе `.9` дал `missing_eos_rate=1.0` во всех трёх seed; `.10` снизил его до 0 только в двух из трёх однодокументных test seed, но это скрывает неправильное место EOS: seed 1 остановился раньше gold EOS, seed 3 выдал EOS позже gold-позиции. `EOS_F1` равен нулю во всех трёх. Нужна отдельная диагностика согласованности слова с role/action и причин ошибки первого перехода. До неё full matrix и BA44 integration не запускать.

### Проверка тестов `.10`
Контракт scheduled sampling и совместимость старого пути проверены: `D:/Ziwago18-storage/v2_impl10_scheduled_sampling_unit_20261119.log` — 21 passed; `D:/Ziwago18-storage/v2_impl10_scheduled_sampling_regression_retry_20261119.log` — 2 passed. Полный core/diagnostics лог выше оставляет 8 известных контрактных отказов и не показывает новых сбоев scheduled sampling.

## 19. Role-Head Autopsy `.11` (2026-11-19)

Инструмент: `scripts/diagnose_v2_role_head.py`; отчёт `D:/Ziwago18-storage/v2_role_head_autopsy_implementation11e_20261119.json`, запуск `D:/Ziwago18-storage/v2_role_head_autopsy_implementation11e_20261119.run.log`. Один seed, 300 train-документов, три эпохи, exact retrieval, I1, первые три шага. Сравнены две модели с одинаковым seed, различался только train `tau_gumbel` (1.0/0.1); обе модели дополнительно проверены на отдельном role-only counterfactual. В обычном oracle-входе передаются `word/lemma/upos` (`The/the/DET`), но не gold role/concept/head/deprel. Пик 1.64 ГБ при cap 4.12 ГБ; обучение заняло 60.0 с.

### OOV-конфаунд в I1 free-run
Проверка частот в закреплённом cache (`D:/Ziwago18-storage/v1_spec/annotated_ud2000.json`) меняет интерпретацию всех автономных I1 результатов. В выбранных первых 300 train-документах поверхности встречаются так: `The=38`, `dog=0`, `that=81`, `barked=0`, `slept=0`. Во всём train split из 2000 документов: `The=216`, `dog=3`, `that=472`, `barked=0`, `slept=0`. Следовательно, при 300 train у `dog` нет ни одной записи в памяти; у `barked` и целевого `slept` нет записей даже во всём train split. В `.11e` exact retrieval подтверждает для шага после `The`: `dog` отсутствует в top-32 и во всей word-support памяти (`base_probability=0`, global record rank отсутствует). Это не низкий decoder score, слово отсутствует в retrieval support.

Поэтому автономный I1 не способен дойти до целевого `slept` по заданным train-срезам. `.9` Oracle Start и `.10` scheduled-sampling I1 нельзя использовать как доказательство за или против retrieval/POP в free-run: benchmark OOV по ключевым поверхностям. Teacher-forced POP на `slept` по-прежнему может диагностировать action-head, поскольку токен подаётся извне, но автономное достижение target не является валидным критерием на этом корпусе.

### 1. `phi` на первом `The`
Для обеих моделей `dim(phi)=276`, `||phi||=2.0`, L2 до gold-`phi` на той же TF-позиции равен 0. Текущий вектор не нулевой и совпадает с gold-вектором шага 0. Нормы сегментов: role embedding 1, input embedding 1, stack 1.414; локальная история, parent role, predicate flags и surface context — 0.

Пустой контекст: `r=START`, глубина 0, стек пуст, `last_action=STAY`; parent role/frame отсутствует, текущий и родительский predicate flags равны false. Значит, нулевые parent/history сегменты — корректный empty-prefix, а не повреждённый вход. Специальный BOS из этой проверки не следует.

### 2. Role-head logits и softmax на шаге 0
У модели `.10` класс `PRED` выигрывает, но его `p=0.599`, не выше порога 0.8; `SUBJ=0.178`, а gold role — `SUBJ`. Action-head уже выбирает правильный `SWAP`. Это уверенная ошибка по argmax, но не тот случай `PRED>0.8 / SUBJ≈0.1`.

| Класс | Logit τ=1 | P τ=1 | Logit τ=0.1 | P τ=0.1 |
|---|---:|---:|---:|---:|
| START | -3.06 | 0.00038 | -3.46 | 0.00013 |
| SUBJ | 3.09 | 0.17847 | 4.88 | 0.55471 |
| PRED | 4.30 | 0.59884 | 3.98 | 0.22588 |
| OBJ | -0.99 | 0.00302 | -0.31 | 0.00310 |
| IOBJ | -1.87 | 0.00125 | -2.07 | 0.00053 |
| MOD | 2.78 | 0.13015 | 3.76 | 0.18082 |
| NEG | -1.55 | 0.00172 | -1.09 | 0.00141 |
| REL | -3.06 | 0.00038 | -3.83 | 0.00009 |
| BOUNDARY | -2.01 | 0.00109 | -3.93 | 0.00008 |
| EOS | 2.35 | 0.08470 | 2.06 | 0.03323 |

Head реально имеет 10 классов: девять не-EOS ролей и отдельный EOS-класс; дамп сохраняет все десять.

### 3. Контроль `tau_gumbel=0.1`
В этом коде `tau_gumbel` не участвует в inference: там role выбирается argmax от `softmax(W_state·h)`. Температура влияет на relaxed CE gradient при обучении. При повторном обучении с τ=0.1 начальный greedy role сменился на правильный `SUBJ` (`p=0.555`, `PRED=0.226`), action остался `SWAP`.

При фиксированных logits и одинаковом Gumbel-шуме hard sample не меняется от τ: в обоих τ-control hard role остался `PRED`; менялась только резкость relaxed distribution. То есть роль изменилась из-за переобученных при τ=0.1 весов, а не из-за прямой температурной настройки inference.

### 4. Причинный role-only контроль и первые три шага
На той же τ=1 модели принудительно заменён только первый выход роли на gold `SUBJ`; action оставлен предсказанным (`SWAP`). Следующее слово изменилось с `more` на `has`, значит роль действительно влияет на последующий retrieval. Top-5 после вмешательства — `private`, `distinction`, `by`, `in`, `of`. Но это не проверка попадания `dog`: поверхность `dog` отсутствует в памяти. На τ=0.1-модели greedy роль уже `SUBJ`, но стандартная траектория по-прежнему выдаёт `more`, затем `radical`; top-5 шага 1 — `MoI`, `third`, `cells`, `police`, `Commission`, и `dog` недоступен как кандидат.

| Условие | Шаг 0 (`The`) | Шаг 1 (gold: `dog`) | Шаг 2 (gold: `that`) | L2 live φ → gold φ на шагах 0/1/2 |
|---|---|---|---|---|
| τ=1, штатный role-head | `PRED/SWAP` | `more/MOD/SWAP` | `radical/MOD/SWAP` | 0 / 1.9653 / 2.5512 |
| τ=1, только роль принудительно `SUBJ` | `SUBJ/SWAP` | `has` | `you` | 0 / 1.36 / 2.60 |
| τ=0.1, штатный role-head | `SUBJ/SWAP` | `more/MOD/SWAP` | `radical/MOD/SWAP` | 0 / 1.3465 / 2.5512 |

Вывод: на первом `The` роль-head действительно ошибается при τ=1, а role-only вмешательство меняет дальнейший retrieval. Но causal-проверка целевого слова невозможна, потому что `dog` OOV в 300-документном bank, а `slept` OOV во всём 2000-документном train split. Следовательно, этот прогон подтверждает начальную ошибку роли, но не устанавливает, является ли она главной причиной free-run коллапса. Gold-aligned L2 на шагах 1–2 уже включает смену поверхности; это мера дрейфа префикса, а не чистая оценка role-head на одинаковом токене.

Acceptance не оценивался; полная матрица и интеграция в BA44 не запускались. По `.11` целевой acceptance/config тестовый срез: `D:/Ziwago18-storage/v2_impl11_role_head_autopsy_tests_20261119.log`, 22 passed. Следующий корректный POP-free-run probe должен брать held-out предложение без запятых, у которого все ключевые поверхности есть в train memory; до его подбора текущие autonomous I1 результаты помечать OOV-confounded. Добавлять BOS или лечить только role-head пока оснований недостаточно.

## 20. Валидный OOV-free POP кейс `.12` (2026-11-19)

Поиск выполнен `scripts/find_v2_oov_free_pop_case.py` по pinned cache `D:/Ziwago18-storage/v1_spec/annotated_ud2000.json`: полный train split — 2000 документов, кандидаты искались в held-out dev/test. Отчёт: `D:/Ziwago18-storage/v2_oov_free_pop_search_implementation12_20261119.json`; cache SHA-256 в отчёте `a8232689754b4e3222073cbc92f57fe9c5a0c617a4510730789c256ddf3fe6ba`.

Найден один кейс: dev, document index 18, целевая позиция 19. Фрагмент `company who 's stated goals include`: opener `who` на позиции 15 делает gold `PUSH`; внутри рамки есть дочерний глагол `stated`; gold action для `include` (VERB) — `POP`, глубина до перехода 1. Между opener и POP нет запятой или жёсткой пунктуации. Предложение не дублирует train. Все точные поверхности от начала предложения до `include` представлены в полном train-пуле; включая `who=103`, `stated=5`, `goals=2`, `include=6`, `Wall=1`, `Street=1` (частоты из `candidates[0].prefix_train_counts` в search JSON). Это валидный тест памяти, хотя редкие слова `Wall` и `Street` делают retrieval сложным.

Autonomous-run runner `scripts/run_v2_oov_free_pop_case.py` создан и прошёл `python -m py_compile`. Первый запуск полного обучения на 2000 документах остановился внутри `FrontierModel.fit()` при импорте CPU PyTorch с `OSError: [WinError 1455]` (загрузка `cufft64_12.dll` не поместилась в Job Object cap). Первый лог сохранён: `D:/Ziwago18-storage/v2_oov_free_pop_run_implementation12_20261119.run.log`; cap 0.99 ГБ, peak 0.91 ГБ.

После предложения поднять лимит проверены `Win32_PageFileUsage`, `Win32_PageFileSetting` и `Win32_OperatingSystem`: paging file не отключён (C: allocated 24,676 МБ, D: allocated 11,264 МБ), свободный commit — 26.81 ГБ; на тот момент свободная физическая RAM была 1.64 ГБ. Признака маленького pagefile не найдено. При логике текущего `limited_run.py` разрешённая память равна минимуму из лимита по RAM и 95% текущей свободной RAM; следующий запуск сделан после роста доступной RAM до 3.59 ГБ, с cap 3.42 ГБ. Он завершился успешно, peak 2.04 ГБ, CPU cap 35%.

Успешный full-train запуск: `D:/Ziwago18-storage/v2_oov_free_pop_run_implementation12_retry1_20261119.json`, лог `D:/Ziwago18-storage/v2_oov_free_pop_run_implementation12_retry1_20261119.run.log`. Seed 1, 3 эпохи, exact retrieval, 2000 документов, `N_mem=41811`, обучение 192.58 с. Free-run завершился EOS за 9 шагов; до позиции target `include` не дошёл и не выполнил ни одного POP. Траектория: `Al → Qaeda → has → has → anthrax → doing → him → . → EOS`; `early_eos=1`, глубина стека всё время 0.

Чтобы измерить требуемую роль `who` и action на `include`, runner дополнен явно маркированным `oracle_prefix_not_free_run` probe. Повтор тем же seed дал идентичный free-run trace и retrieval; отчёт с probe: `D:/Ziwago18-storage/v2_oov_free_pop_run_implementation12_retry2_20261119.json`, лог `D:/Ziwago18-storage/v2_oov_free_pop_run_implementation12_retry2_20261119.run.log`. На gold-prefix перед `who` gold role `SUBJ`, модель выдаёт `MOD` (`P=0.640`, `SUBJ=0.073`); при этом gold `PUSH` предсказывается правильно (`P=0.977`). На gold-prefix перед `include` глубина 1 и `closure_ready=true`; gold action `POP`, но action-head выбирает `SWAP` (`P=0.790`, `POP=0.209`), после oracle-fed `include` глубина остаётся 1.

Gold-prefix retrieval также теряет локальную поддержку поверхностей, хотя они глобально есть в train-памяти: `who` — support false, route global; `stated` — support true, но вероятность `7.21e-5` и слова нет в top-5; `goals` и `include` — support false, route global. Следовательно, наблюдаемы как минимум две независимые проблемы: retrieval-key/neighbor ranking не извлекает целевые слова даже при правильном префиксе; role-head ошибается на `who`, а action-head не выбирает POP на `include` даже при gold-prefix и готовности закрытия. Нельзя свести этот результат только к роли или только к памяти.

Free-run на валидной OOV-free фикстуре пока отрицательный, но диагностически полезный: автономная траектория ломается до относительного придаточного, а gold-prefix probe показывает ошибки обоих голов и retrieval. Acceptance не оценивался. Не добавлять BOS, штраф PRED или изменения BA44 по одному кейсу; следующий эксперимент должен разделить retrieval-контрфакт и обучение role/action-head на той же фикстуре.

### 20.1 Явный стартовый префикс и oracle-start `.12`

Кодовая проверка уточнила прежние гипотезы: `State.key()` уже добавляет нормированную сумму parent role и parent binding в pooled-часть ключа (`state.py`, `State.key()`); не добавлять тот же вектор второй раз. Отсутствие запятой не блокирует POP: `_constrain_action()` запрещает POP только при глубине 0 или незаполненном предикате; `closure_signal` лишь учитывается в `implicit_pop`-счётчике. В целевом oracle-prefix `include` закрытие допустимо, но head всё равно предпочитает SWAP.

Обнаружен отдельный протокольный дефект: `Decoder.run(mode="autonomous", document=...)` использует `document` как reference для метрик, а не как prompt. При пустом состоянии первый retrieval одинаково не обусловлен конкретным предложением; поэтому требовать от него стартового `They` было некорректно. Добавлен необязательный `seed_prefix` в `Decoder.run()` и флаг `--oracle-start` в runner. Seed-поверхность потребляется с предсказанными ролью/действием, без gold dependency fields; последующие шаги остаются автономными. Пустой вызов сохраняет прежнее поведение.

Oracle-start отчёт: `D:/Ziwago18-storage/v2_oov_free_pop_oracle_start_implementation12_20261119.json`; запуск `D:/Ziwago18-storage/v2_oov_free_pop_oracle_start_implementation12_20261119.run.log`. Seed `They` получил предсказанную роль SUBJ и действие SWAP. Несмотря на правильный старт, следующий target `work` отсутствовал в локальном retrieval support; free-run пошёл `happened → been → just → last → where → lived → become → Me → looking → very → said → perhaps → well → same → National → now → again → are → been ...`, завершился EOS на шаге 23. На target позиции `include` выдано `been/PRED/SWAP`, глубина 0; target не достигнут и POP не было. Peak 2.04 ГБ при лимите 2.57 ГБ; обучение 175.53 с; та же конфигурация seed1/3 эпохи/2000 train документов.

Результаты локализуют проблемы по порядку: пустой старт требует prompt, но seed `They` не исправляет retrieval следующего слова; затем неправильные кандидаты не открывают стек. При искусственно восстановленном gold-prefix `who` отсутствует в локальном support, role-head выдаёт MOD вместо SUBJ, хотя PUSH верен; на gold-prefix `include` не выбирается POP, хотя `closure_ready=true`. Значит, не доказана причина «ключ не содержит parent frame» или «нет запятой»; подтверждены недостаточный локальный recall и ошибки role/action-head на конкретной gold-фикстуре. Изменение parent-weight или принудительное правило POP пока не внесено: единственный кейс не задаёт безопасный глобальный порог.

## 21. Курс на интеграцию в SNN: база `.20`–`.22` (2026-11-19)

Изолированный `v2_spec` оставлен диагностическим стендом; полная матрица на `.21` не запускалась. Кейс и исходные замеры сохранены в `D:/Ziwago18-storage/v2_oov_free_pop_v220_oracle_start_20261119.json` и `...v221...json`.

### Базовые структурные ошибки

В gold replay `.18` выяснилось, что 85 из 521 POP не были «запрещены пунктуацией»: child frame не считал AUX вроде `be` предикатом. После отдельного `predicate_seen` для VERB/AUX и очистки ложных PUSH на `that/those` `.20` replay 2000 документов дал 489/489 closure-ready POP, 0 расхождений depth и 0 расхождений executable action. Это измерено `scripts/probe_v2_gold_pop_legality.py`, лог `D:/Ziwago18-storage/v2_gold_pop_legality_v220.log`. В обучающей выборке осталось 489 представимых POP; удаление запятой из условия легальности не потребовалось — `_constrain_action()` уже разрешал implicit POP по структурной готовности.

Прогон `.20` на фиксированном кейсе сохранил негативный free-run: после gold seed `They` первым retrieval ожидался `work`, его exact rank был 2024 из 41811 записей. Gold-prefix `include` имел `depth=1` и closure-ready, но независимая action-голова выбрала SWAP. `.21` ввёл 40-классовую совместную голову как диагностический эксперимент; на том же кейсе POP всё ещё не выбран, а её train gold-POP recall составил 0.836 против 0.894 у независимой головы. Следовательно, совместная голова не переносится в SNN как успешный фикс.

### `.22` hygiene

В `State.key()` добавлена локальная surface-компонента и surface-summary родительской рамки. Исправлена потеря последнего слова родителя при `PUSH`; открывающий маркер записывается в историю родителя и child. В `Decoder.run()` boundary теперь берётся из того же выбранного retrieval-кортежа `(word, role, concept, boundary)`, а не повторно выводится только по поверхности. Запрет POP по пунктуации отсутствует; legal constraint остаётся stack depth + признак предиката текущего кадра. Это база для диагностики, а не заявка на улучшение free-run.

### Живой BA44 → TDR → spiking readout

`BA44AttractorSyntaxBridge.snn_frame_context()` строит затухающие смысловые контексты родительского и дочернего кадров. Маркер клаузы может открыть child после распознанного субъекта NP или предиката; это покрывает относительную клаузу до матричного глагола. На структурно завершённом дочернем предикате следующий кандидат-глагол получает мягкую POP-подсказку, когда родительский кадр ещё открыт (его субъект уже есть либо предикат ещё не закрыт); `who's`/`whose` распознаются как относительные маркеры. Пунктуация не является POP-гейтом, кандидаты не отфильтровываются. Контекст BA44 подмешивается в temporal-spike вход и запрос TDR, а скоринг кандидатов добавляется к общей сумме dendritic/spiking/PC logits. Покандидатная часть имеет явный лимит 512; при большем списке скоринг пропускается с `status=context_only` и `candidate_bias_skip_reason=candidate_budget`, но контекстный вход в TDR и спайковый readout остаётся. Веса `w_ba44_bridge` также дают connector drive; все вклады видны в `ba44_syntax_telemetry` и per-step trace, выключатель — `ba44_syntax_enabled`.

На момент подготовки этой секции full-run на обученных весах не выполнялся; свежий checkpoint текущей топологии отсутствует. Результат без checkpoint и on/off-замер зафиксированы ниже в §22. Эффект на обученных весах остаётся открытым, механизм пока не SHIPPED. Для следующих запусков применяется `tools/limited_run.py` с cap по текущей доступной RAM; историческая цифра ≥10 ГБ из старого loader не является общим допуском.

## 22. Проба BA44 на текущей архитектуре без старого checkpoint (2026-11-19)

По прямому запросу выполнен прогон на `ZiwagoPureSynapticDialogueOrganismV14` из текущего дерева, `checkpoint=None`, seed `20261119`. Это новый случайный организм текущей топологии; v19/v20 checkpoint не подставлялся. Профиль перед запуском: свободно 4.2 ГБ; `limited_run.py` выставил RAM cap 4.03 ГБ и CPU cap 35%. Пик процесса составил 3.97 ГБ; конструктор и диагностический rollout завершились кодом 0. Полный 10-ГБ порог для этой checkpoint-free пробы не понадобился.

Первый запуск при cap 3.60 ГБ остановился во время `torch.quantile` в `promote_scaffold_first()`. Для уменьшения временной аллокации `bounded_masked_quantile()` теперь берёт детерминированную ограниченную выборку напрямую из весов по маске, без полного gather активных весов; максимум — 250 тыс. элементов. Контроли quantile и BA44 прошли 5/5. Успешный повтор использовал cap 4.03 ГБ, поэтому из этих двух запусков нельзя приписать весь выигрыш только оптимизации квантиля: ограничения памяти различались.

На префиксе `The company who's stated goals` контур дал `stack_depth=1`, `closure_ready=true`, `parent_frame_open=true`, без пунктуации; ID `include=2291` присутствовал в 9 кандидатах. В A/B BA44 on/off mean absolute logit delta = **0.004414**, максимум = **0.010273**; top-5 не изменился. TDR работал в `mode=full`, но его пул содержал всего 9 активных токенов и он вернул весь пул, поэтому изменение retrieval support этим запуском не измерено. Кандидатная POP/PUSH добавка получила `status=context_only`, `candidate_bias_applied=false`, max delta 0: `spike_gate=0`, cortical spike sum = 0, L5 norm = 0, spiking feature norm = 0 на свежих необученных весах. Эффект on/off пришёл через BA44-conditioned запрос dendritic/PC readout после подключения `syntax_query`; прямой спайковый канал на случайном организме молчит.

Четырёхшаговый gold-seeded free-run продолжил `The The The who`, не дошёл до `include` и не завершился EOS за диагностический бюджет. Это отрицательный лексический результат на необученных весах, не оценка обучения retrieval или POP. Полный лог: `ba44_current_snn_probe_final_20261119.log`; очищенный JSON-отчёт: `ba44_current_snn_probe_result_20261119.json`; прибор: `tools/probes/ba44_current_snn_probe.py`.

Итог статуса: архитектура построилась и BA44 дал небольшой измеримый сдвиг dendritic/PC logits. Структурная рамка сработала на контрольном префиксе. SNN-кортекс и спайковый кандидатный скоринг в свежем организме пока дают нулевой вклад; качество TDR на большом bank, автономный POP/free-run и phantom-control выключателя на обученной системе остаются непроверенными. Текущий результат не маркируется как SHIPPED.
