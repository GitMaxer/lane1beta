# Lane 1 — предложения к разделённой интеграции исследовательской ветки

Это черновик технического review, а не новый issue/PR, не разрешение на merge
и не активация экспериментального runtime. Источники и все измерения:
[русский итог](AUTONOMOUS_CYCLE_RESULT_RU.md),
[интеграционная матрица](AUTONOMOUS_CYCLE_INTEGRATION_MATRIX.md),
[хронологический журнал](AUTONOMOUS_CYCLE_2026-12-28.md).

## 0. Синхронизация тестовых контрактов отдельно от runtime

Контроль исходной ветки, текущей ветки и pinned main зафиксировал
[V546–548](core_acceptance_audit_v546/README.md). Два дополнительных отказа
ветки были следствием устаревших тестов (новый fresh fixture без опорной
нейрохимии, старый тест мутации immutable geometry). Точные версии двух
тестов с main перенесены в исследовательскую ветку без изменения native
кодa; остальные корректировки явно создают valid fresh fixture и фактическую
clocked receipt перед локальной teacher error, не ослабляют отказы на
persisted missing reference и неподдерживаемые tick receipts.

Обязательные команды проверки: существующие native archive/CA3/eligibility/
projector/dwell/generation/segmented checkpoint тесты и тесты V19
публичного BPE. Для GPT-2 BPE использовать только официальные локальные
vocab/merges с [точными хешами V27](public_bpe_v27/README.md), без модельных
весов. Четыре исторических теста SPEECH-004 требуют отсутствующего
run_experiment.py; не заменять историческую проверку синтетическим
«пройдено». Нужен оригинальный разрешённый runner и его источники.

## 1. Portable isolated owner snapshots (C)

**Модули:** resource_owner_checkpoint.py, resource_owner_timeline.py,
tensor_tree_history.py, tensor_payload_codec.py, checkpoint_series.py,
durable_owner_history.py, streaming_owner_history.py.

- Предлагаемый patch — только явный API для snapshot одного
  GenesisSynapse, caller-owned scope и trusted digest. Без изменения
  default export/load всего организма. Full или split выбирает вызывающий.
- Сохранить строгий отказ при чужом owner, stale digest, неподдерживаемом
  tensor layout/alias, превышении bytes/frames/depth/work/nodes, повреждении
  компонент и несовместимой геометрии.
- Отдельная атомарная публикация без перезаписи, точный digest при seal.
  Не включать user files или неизвестный persisted checkpoint.
- Приоритет — exact storage, не общий throughput: split часто медленнее
  full для частых seek. Streaming снижает удерживаемое логическое
  представление, но не измерен peak RSS.
- Воспроизводимый независимый процесс и public CPU proof:
  [DURABLE_OWNER_ARCHIVE_PROTOCOL](DURABLE_OWNER_ARCHIVE_PROTOCOL.md);
  V495–506, V532–545. Порог допуска — совпадение исходных frame SHA,
  полного native состояния и последующего физического drive/state после
  реальной морфологии; исключительно узкая проверенная область.

    python -m pytest -q tests/test_research_resource_owner_checkpoint.py \
      tests/test_research_resource_owner_timeline.py \
      tests/test_research_tensor_tree_history.py \
      tests/test_research_tensor_payload_codec.py \
      tests/test_research_durable_owner_history.py \
      tests/test_research_streaming_owner_history.py

## 2. Source receipt ledger + exact folded shadow (C/A)

**Модули:** weighted_teacher_ledger.py, weighted_teacher_archive.py,
weighted_teacher_history.py, scoped_teacher_session.py,
folded_rank_certificate.py и соответствующие guarded shadow/history.

- Сохранить исходные физически полученные teacher rows, source owner scope,
  exact coordinates and vocabulary и доверенные original receipts.
- Ревизия удаляет точно определённую исходную teacher row; она не стирает
  запись из native гиппокампа и не гарантирует факт/поведение.
- Folded Gram/compact output — альтернативное explicit хранилище
  структуры weights и shadow proof, не безусловная замена raw
  FP32 decoder. Все несертифицированные решения идут в обычный полный
  fallback. Нужен lifecycle/ABA/concurrency exposure audit.
- Native source gate requires explicit actual vote ancestry API.
  V540 подтвердил, что данный pinned main его не предоставляет;
  [реальное ограничение](main_source_revision_anchor_v540/README.md).
  Не обходить отсутствующую ancestry evidence ради joint quality.
- Source-only exact negative-to-known plan — A; hard/soft retained-anchor
  policies — E, так как matched refresh при полном текущем capture
  даёт те же результаты в малых семьях, а дешёвый capture нестабилен.

    python -m pytest -q tests/test_research_scoped_teacher_session.py \
      tests/test_research_source_revision_plan.py \
      tests/test_research_anchored_folded_revision.py \
      tests/test_research_interference_anchor_selection.py \
      tests/test_research_native_acceptance_contracts.py

## 3. Exact source row representation and explicit DHT queries (C/A)

**Модули:** native_count_latency_archive.py, latent_dual_revision.py,
latent_grouped_reader.py, delta_posting_dht.py, batched_delta_posting.py,
dht_window_dispatch.py.

- Индивидуальные точные count/latency rows сохраняют возможность
  исходной ревизии в обусловленном линейном readout. Нельзя заменять
  exact source deletion нискоранговой аппроксимацией.
- DHT complete scan and posting index only at requested exact semantics;
  не обещать эквивалентность stock approximate lookup. Ускорение
  подтверждено при повторных запросах в одном неизменяемом окне, не в
  произвольном динамическом потоке.
- Продолжить native mutation/eviction and stale-state rejection; не
  включать certified pruning автоматически (отрицательное время CPU).

## 4. Physical clocks and local credit admission (A/E)

Actual local apical update must resolve a physical source tick and zone
receipt. Ненулевой глобальный error norm без фактической записи не
означает изменение apical state. Независимые public probes V566–569
проверяют только реальный local credit and missing/false tick отказ,
не воспроизведение биологической статьи и не whole-organism competence.
Дополнительный refractory dwell только после актуального native evidence;
public observations V558–561 не заменяют отсутствующий historical S003.

## Условия следующего review

1. Независимые команды на актуальном main с явным согласованием API. Ни
   одна экспериментальная политика не включается ради преимущества на
   одном резерве.
2. Actual full-system G3 и private corpus только с отдельно разрешённым
   источником и средой. Hardware/RSS/throughput измерять на целевом
   окружении; опубликовать собственные negative controls.
3. Раздельные PR для тестовых контрактов, isolated snapshot API,
   teacher receipts/folded shadow и exact query. Не переносить весь
   массив research history одним монолитным patch.
4. До release — проверка существующих native failures, source lifecycle,
   rollback, missing assets, stale/corrupt state и поведенческих ворот
   на независимых данных. Источники и экспериментальные выводы хранятся
   даже при отрицательном исходе.
