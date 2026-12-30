# P10 — независимая V12c диагностика raw owner / typed cache parity

**Фактический результат: FAIL_STRICT_PARITY**, fresh CPU seed3601, пять завершённых диагностических arms, 4 одинаковых реальных урока/8 scored positions и 40 физических train ticks на arm (200 ticks суммарно), final exact owner restore true, phase_witness_started false, release_permitted false. Native elapsed266.177 s. Raw SHA256 09e96e73fde9f79432cd9d3e2b044fd48f00906354070b4f0e135cc213fc8f58 /4,521,453 bytes /84 полных строки. Исходная V12b ошибка и P8 артефакты не изменены. V12c actual pristine owner f9bf57f141d962538c0c61f01292fa926234f06745d51c4290949749c290a3e3 и W6b4592e9619dd48cba9c71774c5902e9f2354b8b78d56e8e08535e618bebf0f5 — ровно historical V12b start, same four exact source probes.

## Механизм строгого отказа

| Arm | Actual final W / RNG / native credit | Strict parity vs bare_A | Non-timestamp exact leaf diffs |
|---|---|---|---:|
| bare_A | reference | Reference only |0|
| bare_B | exact | FAIL |6|
| source_only_old | exact | FAIL |6|
| old_clone_source | exact | FAIL |6|
| passive_original_no_reencode | exact | FAIL |6|

Допустимая нормализация только тех четырёх UTC observed_at, что были разрешены заранее в V12b; actual raw и normalized owner digests сохранены. **Bare repeat без установленного observer сам не проходит**, поэтому старый отказ V12b нельзя приписать воздействию наблюдателя на физическую систему.

Во всех четырёх сравнениях шесть точных non-time leaf paths находятся в core._apical_episode_cache.memory_stamp (структура runtime export tuple/items). Flat._language_apical_memory_stamp на lines2851–2861 формирует шесть dependency tuples: (name,id(value),data_ptr,shape,dtype,_version). Пять leaf index1 — Python object IDs у w_ca3_attractors, w_ca3_sdr, w_ca3_salience, w_episode_trace, w_episode_trace_len. Шестой — sdr_column_usage tensor _version (index5), actual значения 0→5→10→15→20 по порядку arms. Это конкретно metadata live cache admission/invalidation, которая вошла в persisted historical receipt; не свидетельство изменения физических weight bytes. Native _language_apical_context проверяет weakref admission, pid, текущий readout/threshold/device/source tensor refs, exact stamp, cache receipt; сохранённое значение само по себе не даёт разрешения на reuse. Но этот metadata leaf остаётся частью текущего strict owner contract, и нельзя задним числом его исключить. Exact final owner restoration проверяется независимо от межarm normalized mismatch.

Следующая инженерная гипотеза — **отдельный prospective cache portability contract**, который либо явно инвалидирует только derived cache перед границей состояния и доказывает неизменное реальное последующее retrieval/physiology, либо раздельно определяет canonical portable content fingerprint и raw provenance fingerprint. Это новое инженерное решение, не расширение текущей нормализации, и не основание объявить уже состоявшийся phase witness. Строгий текущий gate отрицателен.

## Реальный teacher/writer

Все пять arms: same four source IDs and BPE/target prefix, all8 native positions scored, native counts sll8/dendritic8/hippocampal4, 40 actual train ticks each. Shared actual W-applied sum2.50583332777, final W raw bytes 712d9fd933422d916641898a0fc92b0856e0a028a17b012aca2ee0a73496f8d0. Global RNG and organism RNG equal post across arms, normalized language provenance exact. New passive original vs old cloned actual writer: 8/8 exact 17 compared fields: teacher 516D read hashes, full50257 score hashes, native error hashes, raw gain/dose, before/after W, exact rounded delta certificates, actual target error/rank and physical tick/zone phase, actual encoder/mesh update norms. Historical old clone V12b observed writer receipt JSON objects reproduced 8/8 exactly by V12c old clone. New passive does not patch _learn_token, no extra observer encode. Bare arms don't expose full read/score bytes, so equality of those specific bytes with bare cannot be directly claimed; exact shared native pair credit, W chain and physical tick dose are directly supported. Native error hash compared as actual receipt; numeric target error independently checked from full scores, no false rehash claim for absent full error tensor bytes.

## Независимая проверка полноты field export

Streaming verifier consumes each canonical sorted typed-path tree from native gzip file, rehashes scalar leaves with exact typed native framing, verifies full child/container Merkles and raw/gzip SHA/count, validates only exact timestamp paths and recomputes independent normalized Merkle. Every native reported leaf difference/ancestor category compared to independently merged exact field lists; no broad path omission. Tensors/long scalars in the export have digest + dtype/shape/length only, so raw tensor bytes are not independently reconstructed; equality is checked on actual native fingerprints from pinned exporter. No memory explosion: streamed sorted postorder tree, only pending child hashes retained. Actual pristine559,664 field rows, each post-arm570,013 (3,409,729 unique field rows across six exports). Pristine:459,656 recomputed native scalar leaves,97,186 container Merkles,2,822 hash-only leaves. Every post:468,635 recomputed scalars,98,142 containers,3,236 hash-only leaves. Four comparisons each yield exactly10 raw leaf diffs (4 reviewed timestamps +6 cache stamps) and22 changed ancestor containers; independent normalized Merkle differs in every comparison. Final streamed independent audit wall214.695s, peak RSS145,708KiB (~142MiB), no owner, no duplicate raw. See result.json for per-arm counts, field/index hashes, raw/normalized root, timestamp witnesses and compact exact leaf difference evidence.

No teacher/free panel, phase comparison, calibration or acquisition efficacy in this diagnostic. P10 does not create a native owner. Reproduce (underlying native raw/field archives are preserved by runner owner):

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    python3 audit_v12c.py V12C_RAW.jsonl FIELDS_DIR --historical V12B_RAW.jsonl --out result.json
    python3 -m unittest -v test_stream_fields.py
    sha256sum -c SHA256SUMS

Exact current source pin inventory V12C_SOURCE_PINS_FROZEN.json, six actual field export compressed/raw pins FIELD_EXPORT_PINS.json. Original V12c native log empty (actual terminal status FAIL_STRICT_PARITY is a controlled diagnostic outcome, not exception).
