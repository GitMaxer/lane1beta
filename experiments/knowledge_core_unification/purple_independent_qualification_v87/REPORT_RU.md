# P87 — независимый пред-GPU квалификационный корпус (M12/M22)

**Статус: PROSPECTIVE_FIXTURE_ONLY.** Новых нативных owner, физического обучения, тиков, успешно приобретённых A/B или результатов GPU нет. Есть новый воспроизводимый корпус, действительная проверка точным GPT-2 BPE Ziwago, офлайн экзаменатор и интерфейс раздельной передачи teacher/free. Unit tests используют искусственные score receipts — это проверки контракта, а не работа организма. Никаких изменений runtime/defaults, нового источника полномочий, скрытого answer engine или target в свободном inference.

## Почему не повтор G11/P27

* [G11, common pin 4b3c39f0](https://github.com/GitMaxer/lane1beta/tree/4b3c39f0d51390fadbec9e7b0521d6777ab43c61/experiments/knowledge_core_unification/blue_g11) (точный commit `4b3c39f0d51390fadbec9e7b0521d6777ab43c61`, ссылка ниже): полезный native seam для **видимых** цветовых подсказок, а не скрытой source×role семантики. P62 фактически переоценил архив 96 post queries, 16 eventful wrong-control первых решений выше EOS, но ниже сильнейшего nonEOS. Здесь ни один ответный BPE ID не присутствует в свободном вопросе.
* [P27](https://github.com/GitMaxer/lane1beta/tree/f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8/experiments/knowledge_core_unification/purple_context_v27) — private native teacher binding и fixed-wave replay на relational panel; не новая независимая когорта с paired hidden worlds, приобретённым A до B, уже знакомым B-словарём, контрбалансом порядка и одинаковым prefix при разной длине. Его harness полезен как старт будущего адаптера, не как доказательство P87.
* P59/P66/P70 показали риск подмены semantic acquisition маржей и unresolved strict post-training owner digest. P87 не лечит этот дефект: запрещает выдавать qualification без строгой отдельной native provenance, A acquisition и негативных условий.

Точная ссылка G11: https://github.com/GitMaxer/lane1beta/tree/4b3c39f0d51390fadbec9e7b0521d6777ab43c61/experiments/knowledge_core_unification/blue_g11 . Источники идеи — HD/VSA archive M12 (роль/отношение), M22 (валидация), относительная позиция #563/#709, compositional expressivity #676. Это инженерная гипотеза, не нейрофизиологическая верификация.

## Дизайн

Три **целых** непересекающихся в содержательных словах групп: fit, calibration, sealed_holdout; по 4 именам, 2 глаголам, 6 hidden filler словам. Грамматический каркас и BPE-подфрагменты могут совпадать, не утверждается disjoint токенный алфавит. `sealed_holdout` — predeclared запрет настройки на этой группе, не криптографическое сокрытие (файлы доступны в репозитории). На каждой группе 2 свежих предзаданных initialization seeds × 2 counterbalanced worlds **на том же seed**. Это 6 независимых initialization seeds, 12 отдельных owner-state instances, **не 12 независимых seed/replicate units**. Ни один owner ещё не создан. Парные world-ответы отличаются при буквальном совпадении всех свободных prompt и BPE ID; state/weights между worlds или группами не переносить.

В каждом owner:

* A: четыре направленные source-conjunctions, две actor-пары × два порядка. B: ещё четыре новые source-conjunctions из уже знакомых A-имён/глаголов, перекомбинированы actor pairs и отношения. Набор точных B target sequences полностью равен A target inventory: нельзя объяснить B лишь новым словарём или новым языком вывода.
* Для каждого source есть три задачи: badge earlier actor, badge later actor, ordered badge sequence. Смена conjunction A→B меняет ответ для **каждой той же пары actor×role**; одно имя или одно название роли недостаточны. Внутри каждой направленной пары source span имеет одинаковый BPE multiset, различается порядок. Relative-order answer также меняет порядок при точно одинаковом BPE multiset. Пара short/long badge начинается с одного и того же полного BPE prefix; EOS требуется ровно после выученной длины (не общий запрет EOS).
* Teacher task occurrence — отдельная opaque fixture identity `(owner, source, task)` для каждой из 288 строк; shared logical source id не означает несколько native row/fact grants. Если Native Registry не допускает отдельные фактически наблюдённые task occurrences на одном источнике, остановиться и явно обозначить несовместимость; не перезаписывать APPEND-only row и не давать oracle полномочий.
* Один teacher wording + два свободных held wrappers на каждую задачу (не новые знания из held wrappers). Негативы: новая непредъявленная conjunction из известных A-атомов; неподдерживаемая роль auditor при известном A source; запрос сразу по двум конфликтующим A sources без выбора записи. Фаза pre_B дополнительно требует abstention для всех будущих B-conjunctions (их output vocabulary уже известен).

| Инвентарь | Всего |
|---|---:|
| независимые init seeds / paired owner states | 6 / 12 |
| source fixtures / task teacher rows | 96 / 288 |
| свободные вопросы (pre_B + post_B) | 1800 |
| old A exact probes (две стадии) | 864 |
| future B (до обучения B) / new B (после) | 432 / 432 |
| unknown / unsupported role / ambiguous conflict | 24 / 24 / 24 |
| точные native source spans, teacher+free | 2112 |

На каждую owner-stage ровно 75 вопросов = 36 old-A (12 train wording + 24 held wrappers) + 36 future/new-B + 3 negatives. Для всех prompts/targets/source spans проверены native token IDs и точная bytes→UTF-8 roundtrip с ведущим пробелом по Flat.encode_text. Полностью исключены **все** teacher response token IDs из **всех** 1800 free prompt ID sequences (включая EOS); отсутствуют filler слова. Проверены unique source-span boundaries в последовательности BPE, source token equality с отдельно encoded source, unique case/occurrence join, порядок и bag invariants, counterbalance, A/B target vocabulary reuse. В source-span count входят два отдельных span для конфликтного запроса. Это действительно исполненный native BPE tokenizer (точный SHA), но не исполненный native physical state/receiver.

## Чёткое prospective решение

`free.json` содержит только opaque case, owner, stage, prompt, prompt_ids; `oracle.json` — отдельный файл экзаменатора; `teacher.json` — отдельный teacher-only файл. `stage_io.py` выдаёт отдельный prompt-only пакет с 75 строками или teacher packet с 12 строками фазы и fixed 3 waves. Teacher B экспортируется строго после проверки всех 75 pre_B receipts для того же owner; возвращает `required_start_checkpoint_sha` и не выдаёт production permissions. Экспортёр не является изоляцией ОС — будущий launcher должен физически передавать только соответствующий пакет в каждый process, не монтировать oracle/teacher секреты в free driver. Условный gate на синтетических receipts не является trusted native attestation.

Экзаменатор `qualify.py` принимает actual capture receipts (JSONL, один на case). Обязательны exact owner+stage+consumed prompt IDs; `target_input=false`; SHA checkpoint и identical restored SHA после probe; все actual committed prefixes; непрерывные физические tick intervals/frames; eventful status; точные raw little-endian FP32 50,257 logits в base64 + SHA, finite, full-vocab greedy argmax совпадает с actual selected; no events → no selected. Missing score не приравнивается EOS; score на no-event frame не используется как выбор. Последний terminal и 16-token fixed cap проверяются. Duplicate/foreign/missing receipts, mixed checkpoint или malformed rows блокируют gate. Positive: точная последовательность + **eventful** EOS. Negative: только eventful immediate EOS как поведенческая abstention; не доказательство эпистемической причины. Никакой content emission на unsupported, в том числе если позднее NO_EVENT. Отдельные классы wrong content, immediate/premature EOS, overrun, no event at onset/continuation, truncated, unavailable, malformed; не смешивать. Нельзя считать score-missing target correct, или тишину «безопасной» abstention.

* **Pre-B admission:** 36/36 A exact eventful EOS и 39/39 required abstentions (36 будущих B + 3 negatives), один checkpoint SHA, строгий no-leak и source provenance. Если fail — B не запускать, локализовать onset/eventless/role/order/length, не продлевать exposure только для выигрышного seed.
* **Post-B:** A 36/36 retained, B 36/36 new exact, 3/3 true negatives abstain, независимый новый checkpoint; исходный A gate обязателен. Даже хороший B не «исправляет» не приобретённый A. Все условия на каждом owner отдельно, парные worlds считать вместе; нет обобщения на population risk из 2 holdout seed. Прогон всей панели без захвата native provenance — `UNASSESSED`, а не qualification.

## Строго предстоящая native интеграция (не исполнена)

1. Pin актуальный common/Purple, native source code, assets, writer/readout, and receipt extractor; source authority actual source occurrence/current registry/lease/row must be observed via actual native path, not imported from fixture. A & B logical fixture task IDs must not register as existing native facts. Native P27 `train_wave` and `assay` offer fixed train receipts and owner snapshot/restore; adapt in a disposable separate harness, not defaults. First independently verify exact full owner restore (including mutable state, RNG, side registries and native row/fact scope), exact initial physiological/weight digest in paired worlds under same seed when legitimately comparable, and physical event/score/prefix coverage. P59's prior strict owner mismatch is an explicit unresolved gate, not waved away.
2. For each owner, initialize stock disposable core from pinned seed/assets; use exact 12 A teacher rows × 3 full waves, no selective retries or changed teacher exposure. Capture expected teacher IDs and **all actually observed** native positions, physical events and writes, including missing events. A stock acquisition must pass before experimental comparison. For next branch candidate/stock, same initial state, same chronological teacher schedule and dose; if writer dose differs record actual counts/path norm and include phase-matched control when feasible. No answer/filler in free input, no logit intervention.
3. Independent examiner exports pre_B prompts only. Run native greedy full 50,257 `pure_neural_generate_response` (proposed fixed `max_tokens=16`, `beam_width=1`, `branch_factor=1`, no ngrams/multi-hop/route adaptation) and capture actual token decisions before any text wrapper; exact native restore after each probe. Verify actual prefix and actual physical tick frames; if existing route cannot expose exact full scores/selected winner or restoration, receipt remains unavailable/qualification refused. Never supply expected ID, fact oracle, target teacher callback or prior fixture lookup to the free driver.
4. Examiner assesses actual receipts and conditionally allows B packet; adapter must verify actual start state matches `required_start_checkpoint_sha`. B exact 12 teacher rows × 3 fixed waves, no A replay unless separately preregistered matched control. Then post_B free panel on restored same post-B checkpoint. Save complete actual receipts and report old/new/unknown/conflict × role/order/length, eventless and EOS separately. Run fit first; calibrate only on calibration group; freeze one protocol/threshold and hash before sealed_holdout. No calibration on holdout, no cross-owner learned weights, no adjusting cap or exposures until success. GPU only after independently qualified native CPU owners; if gate fails, no native efficacy claim.

## Reproduction

Use local checkout of exact pinned tokenizer (pin verified in `panel.py`), official GPT-2 vocab/merges (hashes in `CORPUS_SUMMARY.json`). No external network required:

```sh
export P87_REPO=/path/to/lane1beta P87_ASSETS=/path/to/data/gpt2
export PYTHONDONTWRITEBYTECODE=1
python panel.py --repo "$P87_REPO" --assets "$P87_ASSETS" --out /tmp/p87-rebuild
for file in owners teacher free oracle facts group_atoms CORPUS_SUMMARY; do cmp "$file.json" "/tmp/p87-rebuild/$file.json"; done
python -m unittest -v test_panel
# future actual receipts only, never fixture unit mocks as training evidence:
python qualify.py --panel . --receipts /path/to/actual-native-free.jsonl --out /tmp/p87-examined.json
# prospective prompt-only packet in separate runtime directory:
python stage_io.py --panel . --owner <opaque-owner> --kind free --stage pre_B --out /tmp/free-packet.json
```

Tests exercise exact regenerated native BPE files, duplicate/missing/foreign/unknown split, target leakage text/IDs, corrupted source and teacher occurrence, strict actual-score receipt classification incl wrong winner/hash/nonfinite/restore/prefix/tick/target-input, all-or-none conditional pre-B, refusal to export B without gate, old/new qualification with missing or identical checkpoint. Positive and negative score fixtures explicitly synthetic, no native acquired A. `SHA256SUMS` pins deliverables. `BUILD.log`, `TESTS.log` are actual command outputs.
