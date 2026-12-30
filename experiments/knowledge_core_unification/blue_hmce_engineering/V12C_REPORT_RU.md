# V12c — диагностика фактического V12b passive parity отказа

Actual fresh3601 V12b завершился строгим FAIL **до** phase witness.
W, global и organism RNG, exact normalized provenance, 40 physical
ticks, native counts и pair-credit receipts совпали, но whole owner
digest, даже после exact ранее установленной timestamp-only metadata
нормализации, отличался. Причина неизвестна; raw V12b сохранён,
ничего дополнительно не исключается. Ни teacher/free фазовый вывод,
ни native credit qualification в этом результате недопустимы.

Новый пассивный наблюдатель `PassiveScope` **вообще не патчит** native
`_learn_token` и `_update_projector`, не выполняет глобальной
подмены. Existing `ar.train` scope входит перед штатным `loop.learn`.
В этот момент реально существует `_PREDICTIONS[loop]` с exact
physical out object, validated credit stamp и actual score tensor;
снимается read через чистый `decoder_input(last_features)`, обычный
score→error + gain и tiled exact expected FP32 W delta. Оригинальный
native learn выполняет все нативные шаги и writer, затем observer
сверяет actual last_token_error, actual applied norm, actual post W
hash, eventful/update count и prediction receipt consumption.
Явная нулевая мутация actual writer callback. Source observer
проверяет exact actual decoded training prompt и GPT2 bytes уже
закреплённых native training input IDs, не вызывает дополнительно
`encode_text()`.

Новый диагностический runner fresh3601, тот же исходный owner/RNG,
4 lessons per arm (один literal source на каждую независимую группу):
1. bare_A;
2. bare_B, независимый повтор обычного stock;
3. source_only_old, только старый V12b source wrapper, исходный writer;
4. old_clone_source, точный замороженный V12b observer;
5. passive_original_no_reencode, новый наблюдатель без writer patch.

Перед каждым arm exact pristine snapshot, owner hash, W и tick
restore; после — полный raw owner hash, normalized only prior
observed_at fields (точные paths/values), exact global+organism RNG,
actual pair receipt and native counts. Дополнительно **каждый**
typed leaf/shape/container state path fingerprint, exact native
tensor dtype/shape/bytes digest, signed float bit patterns, typed
mapping key/array index, per-container Merkle, полный gzip field
inventory и лист raw отличий с точным path. Container ancestors
отделены от собственно отличающихся leaves, не игнорируют changed
key/missing field. Только точные заранее подтверждённые четыре
`core.language_memory_records[i].observed_at` допускаются как
reviewed wallclock metadata; все прочие изменения остаются в
non-timestamp diff. Вывод причинности требует сравнения bare_B
(фоновая воспроизводимость), source-only и old/new observer.

Gate PASS исключительно если bare_B **и** новый passive mode
совпадают по всем нетаймстемповым state fields, full normalized
owner, W, RNG, pair-credit и actual ticks. Старый clone FAIL
остаётся FAIL даже если новая реализация проходит. Любой другой
мismatch — отказ, никаких дополнительных допущений. Этот runner
завершается на parity; actual phase witness и full acquisition
не запускаются даже при PASS до следующего разрешённого этапа.

3/3 tests PASS: реальный native SLL predict→learn на tiny synthetic
cortical fixture, actual stock W expected/last-error/eventless
parity, ни одной установки writer method; fieldwise path exact
signed-zero/dtype/container and unrelated metadata mutations
не проходят. Exact source/assets/runtime preflight PASS. Actual
новый Flat owner не запущен инженером.

Команда из корня Blue (при отдельном авторизованном native slot):
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/knowledge_core_unification/blue_hmce_engineering/run_diagnostic_v12c.py \
  --repo "$PWD" --assets /tmp/lane1-ask-assets --out /tmp/blue-v12c-3601.jsonl --fields /tmp/blue-v12c-3601-fields --seconds 1200
```
V12, V12b, runtime/main, peer branches untouched.
