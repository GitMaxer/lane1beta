# P22 — independent G13e additive v2 pre-prediction authority review

**Объём:** только аудит кода и отвязанные adversarial fixtures, без нового организма или обучения. Исходный нативный отказ G13e 3665 не переписывается. Проверяем prospective v2, не его ещё не полученные нативные результаты.

В актуальном нативном `Flat._train_wave_with_neuromodulator_reward` легитимный `Pair.stimulus_ids` считывается до `decode_tokens`, `_prepare_language_query`, `_decoder_query`, затем `_language_token_components(q,prefix,pos)` и `learn`. Поэтому дополнительная реальная `encode_text` проверка у входа actual prepare перед выбором полюсов корректирует прежнюю хронологию свидетельства. Нативный `require_quiescent_prediction_credit` проверяет реестр одноразового незавершённого кредита; нельзя искусственно очищать этот реестр или восстанавливать владельца при наличии кредита. V2 переносит source-route guard до prediction и сохраняет независимую проверку перед native learn, а при отказе с pending credit явно помещает владельца в карантин.

Первый независимый срез **4e766713015123c2eec36864c9f0687923443586d735a2fb53a0c080876bbfb1** не соединял фактически переданный q в teacher component с ранее наблюдаемым decoder и не перепроверял живой Pair в момент prediction. Отдельно подменили q реальным отличным по raw SHA вектором (roll), изменили первый ID в живом Pair после успешного prepare и изменили форму q без изменения raw байтов. В каждой из 3 режимов (source_qualified, order_sham, stock) все 3 подмены пропустили вызов симулированного teacher component, несмотря на правильную предшествующую route trace. Это намеренный adversarial fixture, не свидетельство фактической подмены во время нативного запуска.

Автор поправил prospective код: на входе actual prediction проверяется живой consumed Pair, единственный фактический decoder receipt (включая stock fallback), точное typed q, исходный source memory и текущая authority. Независимый повтор на **46e2749699d8667608466a3de0489fdd82cf4fe0074533bf787337354227ce8e**: 3/3 неизменённых fixtures прошли; **9/9** подмен отклонены до teacher component и до выдачи prediction credit. `adversarial_v2.py` использует предоставленный fixture с реальными нативными методами выбора/prepare/decoder, но simulated teacher и физикой; проверка не заменяет нативные стадии. `draft.json` и `amended.json` сохраняют все 12 строк каждого среза, точные отличающиеся хэши/формы и ошибки. Исходный и исправленный snapshots сохранены отдельно; чужие файлы не редактировались.

Финальный срез автора **e038ee7832b87b16c37fd30727d5b68883881254d64e67842c090b72d7760efb**, дополнительно сохраняющий полную typed q receipt и перепроверяющий Pair source dataset/split/IDs на prediction, снова независимо прошёл 3/3 чистых и отклонил 9/9 подмен. Финальный runner bc6d493433e8fb51299d9b4f66b3d7e343176139a3bc5b2b8cc9e0f131f5567e сохраняет отдельную проверку фактического cap decoder_component.q перед writer. Этот writer join прошёл обзор кода, но ещё не проверен новым native owner в P22.

В фактическом V2 runner остаются два позиционных guard, реальный native writer, последующая quiescence, полная проверка физического source-memory, rollback/карантин. Это достаточная локальная prospective проверка границы source authority, но не доказательство acquisition, равной W/physical дозы, неизменности всех полей или эффективности. Также stock может иметь 1–2 полюса (заведомо не matched физический контроль), а reverse — это изменение physical order **и** derived native motor.

Воспроизведение из корня Blue с существующей CPU venv:

```bash
r=experiments/knowledge_core_unification
p=$r/blue_hmce_performance/P22
export PYTHONPATH=$PWD:$(find "$PWD/$r" -maxdepth 1 -type d | paste -sd:)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$p/adversarial_v2.py"
python "$p/adversarial_v2.py" --candidate "$p/amended_v2.py"
python "$p/adversarial_v2.py" --candidate "$p/final_v2.py"
(cd "$p" && sha256sum -c SHA256SUMS)
```
