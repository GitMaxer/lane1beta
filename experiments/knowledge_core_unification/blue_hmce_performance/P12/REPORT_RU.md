# P12 — независимая V12d диагностика portability кеша, actual seed3601

**Отдельный результат:** SCOPED_CACHE_PORTABILITY_DIAGNOSTIC_PASS для механической cache portability, не raw parity и не teacher/free phase gate. Actual raw 11,736,401 bytes/81 records SHA256 aa6aed6a3fcfc32cd867ecaea0c406cc5f8b4492de5f7194ffb1a1134de404dc, native wall728.394s. Три arms bare_A, bare_B, passive_original_no_reencode от одинакового исходного owner/W/tick; 12 обычных native уроков (120 физических train ticks), 24 свободных read-only panels (144 actual eval ticks), 6 direct probes по два вызова native cache. Ни одного active writer, teacher/free calibration/phase witness, experimental admission или production release. Prior V12b/V12c strict FAIL сохранены как отдельные факты, исходные P8/P10 не изменены.

## Native cache birth, stale payload and exact current dependency state

Во всех трёх arms 8/8 обычных training cache calls фактически recompute (0 hits, seven q changes); actual cache invocation query bytes, dependency content digests, threshold, resolver results and returned semantic payload scope signature exact across arms. В течение этих 8 calls dependency content не менялся; actual birth bank пуст (0 poles), историческая последняя cache semantic payload no_poles. После native batch writes bank4 rows, retained historical raw cache bytes и stamp остаются от последнего вызова. Независимый аудит связывает historical receipt непосредственно с последним actual training cache birth: точные raw cache SHA, semantic payload и raw memory_stamp, затем текущий dependency content уже другой. Не выдавать сохранённый исторический payload за текущее состояние.

Фактические шесть native dependency tensor content fingerprints (w_ca3_attractors/sdr/salience, episode_trace/trace_len, sdr_column_usage) каждого post-объекта напрямую совпали с шестью tensor leaves в полном raw owner typed field export, по shape/dtype/actual digest. Из полного raw cache key bytes, native tuple memory stamp и actual payload независимо пересобран **точный typed native cache digest** и отдельный runtime-export subtree Merkle; они совпадают с actual cache receipt и полным field export. Payload без stamp не подменяет raw owner. All same current dependency content and threshold across arms.

## Строгое raw state: различия не скрыты

bare_B и passive_original_no_reencode по отношению к bare_A сохраняют точные raw non-time различия в шести известного типа metadata leaves: Python IDs пяти cache dependencies + sdr_column_usage Tensor._version 0→5/10. Ровно четыре разрешённые ранее UTC observed_at timestamps исключены из независимого normalized Merkle; остальные шесть остаются отличающимися, raw/normalized owner parity false. Никакой дополнительной нормализации pointer IDs или version. Все иные non-time leaves и actual RNG/W/teacher credit одинаковы. Versioned отдельная classification сообщает местоположение metadata, не выдаёт новую raw-owner equality. Native source guard admission требует живой cache object/readout weakref, same PID/device/threshold/query, current memory stamp, signature и live source identities; raw historical cache alone never authorizes reuse.

## Прямой actual native lookup: исторический vs явный cold

Каждый arm: restored historical cache с содержимым no_poles **не проходит hit admission**. Первая реальная native lookup вызывает resolver ровно один раз, возвращает нынешний unique row3, trace/resonance/status; вторая lookup на том же q фактически hit, 0 вызовов resolver, exact same cache payload. Explicit invalidation удаляет только disposable derived receipt и weak live proof; изменения native dependency content/stamp отсутствуют, raw owner должен отличаться, raw equality claim false. В cold condition те же actual return payload and recompute/hit order [1,0]. Across modes/arms scoped query/dependency/actual hit+resolver/payload signature identical; prior no_poles changed on recomputation in all6 probes, это нормально и доказательно для stale history.

Offline verifier независимо вычисляет conjunction всех11 actual admission flags, проверяет same query/stamp по реальным bytes, cache dict hash, live dependency content map, resolver call count/results и exact hit payload; weak-ref identities/PID proof сами по себе исходят из pinned actual observer (не реконструируются из Python object addresses offline). Full raw snapshot before/after each direct probe internally asserted by pinned runner; per-panel raw rollback and terminal normal owner stamp observed. Cold full runtime tree не экспортирован отдельно: доказательство scope invalidation основано на pinned exact operation, actual before/after cache+dependency receipts and W/tick/update guards, followed by exact raw original owner rollback, а не утверждении independent bytewise cold tree equality outside cache.

## Actual free full vocabulary/physical outcome

| Arm | Native panels | Historical vs cold full raw native pairs | Cache semantics pairs | Raw strict owner parity |
|---|---:|---:|---:|---|
| bare_A |8|4/4|4/4|reference |
| bare_B |8|4/4|4/4|FAIL |
| passive_original_no_reencode |8|4/4|4/4|FAIL |

All 12 pairs same actual full raw native result/rank/receipt/event signatures (no caller waiver whatsoever); B/passive each8/8 same-source mode panel exact vs A. Whole vocabulary50,257 FP32 score bytes, typed native rank feature/read hash, argmax, physical frame sequence, output/EOS and actual native tensor hashes independently checked. 24/24 eventful first decisions and exactly24 full score arrays. All chose immediate EOS, so unchanged physical retrieval is **not** healthy generation or evidence of improved acquisition. Actual free cache lookup for four probe prompts returns unique row0,1,2,3 in sequence, two modes each; all independently recompute once, do not hit prior historical proof. Raw actual apical cache call q is the native syntax_query after syntax drive (pinned Flat source3050–3114), not necessarily raw decoder cap q. Compare the actual cache q bytes and scoped semantic signatures rather than treating raw cap q as same intermediate or reconstructing syntax drive.

Each historical-restored free panel starts/returns exact raw post-training owner; cold panel starts/returns its own distinct raw cold owner, W/tick/updates identical, then exact post-training raw historical snapshot restored. Each arm terminal raw_post_owner_preserved and whole terminal actual_owner_restored true. Exact prior V12c same initial/probe passive writer receipt JSON8/8 reproduced despite added cache observer; no external teacher/geometry modification.

Zero phase/admission. Scope supports prospective **cache portability certificate** engineering with exact raw owner still preserved. Does not pass V12b/c raw parity, does not admit phase witness, learning credit or production rollout.

## Reproducibility

    export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python3 audit_cache_v12d.py RAW.jsonl FIELDS_DIR --vocab GPT2/vocab.json --prior-v12c V12C_RAW.jsonl --out result.json
    python3 -m unittest -v test_cache_audit.py
    sha256sum -c SHA256SUMS

Actual three field exports independently streamed (each570,013 fields; 1,710,039 unique rows total, each468,635 recomputed scalar native hashes,98,142 container Merkle,3,236 native tensor/long-scalar digest-only). Verified exact three gzip/raw export manifests; audit wall109.889s, peak RSS171,316KiB. Prior V12c strict refusal archive SHA verified, same raw initial owner/probe and entire passive teacher writer receipts8/8 exact. Via frozen P10 typed Merkle verifier, full actual source pins V12D_SOURCE_PINS_FROZEN.json, P10/P11 helpers pinned. No duplicate native raw. Frozen prefix A/B reports retain exact partial results and are not terminal proof. Synthetic tests exercise actual hit/miss, strict stamp inequality despite equivalent payload, bad proof/raw hash, explicit invalidation no raw equality claim, exact reviewed metadata-slot classification.
