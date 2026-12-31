# M12–M13 — однократные и многотокенные упоминания, источник идентичности

База Orange M11 `c0bbe7154dd25c8c0df5ae8ec321d6ecd55717b6`,
Wave15A. M07–M10 могли обрабатывать только два повторяющихся имени,
каждое одним BPE-токеном. Это не жизнеспособное ограничение для входа.

## M12: predicate-first source-qualified span parser

Механизм `SpanGrammar` использует learned scope/anonymous operator
из M08 и actual HDC predicate candidate из M09. В каждом clause
перебираются bounded непрерывные интервалы; shortlist только по
наблюдавшейся lexical receipt fingerprint (не значение, не identity
ответа). Действительное текущее чтение affordance из HKB M обязательно.
Анонимный predicate slot привязывается к точному найденному интервалу,
learned function views слева/справа определяют orientation/polarity.
Упоминания — два оставшихся span candidates; их повторяемость и длина
один BPE больше не требуются. Clause separator/terminal достаются
из learning, multiple predicates/known function landmarks внутри
предполагаемого participant span или неоднозначный operator отвергаются.
Незнакомый semantic predicate не становится знакомым за счёт похожести.

**Actual native GPT2 tokenizer + 64D CompositionalVSABPEEncoder**,
без Flat/физических тиков, unchanged weights/base bins/learn_updates.
3 seed ×2 widths, 96 новых сущностей из 192 непересекающихся с train
BPE name tokens на seed, 24 held groups ×16 voice/polarity комбинаций.
Внешние affordance observations для held lexical forms отдельно
зарегистрированы в M. Эталон span boundaries независим от parser
(реальные BPE offsets из авторского текста); он не используется как
вход в parsing.

| Held cases | Exact role spans + polarity | Errors |
|---|---:|---:|
| One-shot single-token entities | 2304/2304 | 0 |
| One-shot multi-token entities (2 BPE, 4 distinct participants) | 2304/2304 | 0 |
| Known multi-predicate ambiguity, unknown/unsupported predicate, contrastive scope | 576/576 refused | 0 accepted |
| Rare prefix/trailing filler outside real participant | 288/288 candidate offsets wrong | 288/288 exact observed span witness mismatch |

Последняя строка важна: неизвестный filler всё ещё может попадать в
candidate interval, **parser сам не устанавливает world identity**.
Нельзя выдавать эти интервалы за надёжный semantic parse. Двойной
контроль в M13 устраняет ложную квалификацию по настоящим source
receipts. 5472/5472 flat equal-information parity (same exact lexical
shortlist, same source fact authority, flat read vs distributed recovery).
0 known before acquisition на отдельной 32-query initial control per
panel. В данном fixture 2 BPE на имя — составные имена, не произвольные
длинные слова, nested syntax/реальный corpus не квалифицированы.
Known extra predicate in proposed mention первоначально пропускался;
отдельное исключение из всех candidate lexical hits устранило 144/144
таких допусков (development result отдельно не объявлен победой).
Unit test подтверждает single-use multi-token role spans, polarity,
extra predicate refusal, revoke and exact witness rejection.

## M13: durable mention binding derives identity only from actual source

`Ledger`: derived source-pinned lexical binding table, не новый fact
owner. Внешний sensor observation связывает точную 64D view sequence
с role_index **действующего** receipt существующего shared ExperienceCore.
Identity берётся из фактической HKB source record, не из текста/запроса.
Code rank + exact lexical fingerprint, all current groups; два
независимых source groups подтверждают identity. Другая identity на тот
же span => conflict даже при меньшем support. Один source role не может
быть повторно использован для другого lexical binding. Revoke и revision
не дают stale binding пройти, unrelated source revisions сохраняют
всё актуальное. Исторический archive сохраняет только receipts, lexical
fingerprints/codes and source-derived identity; canonical SHA, историческая
role identity проверка, freshness against current source at resolve.
Не подпись, внешняя связь sensor-to-source остаётся declared observation.

End-to-end gate `mention_grounding.read`:
1. Current M-backed predicate + learned role/polarity => span candidates.
2. Обе позиции разрешаются по независимо зарегистрированным mention
   receipts (не ручное совпадение строки с ID).
3. Query orientation, оба source identities и фактический event scope и
   polarity должны соответствовать действующим Atlas event witnesses.
4. Реальный shared VASA→HKB M→frozen law. No write permission.

Две actual native input панели seed17759/256 и seed17761/512, shared
ExperienceCore synthetic external observation, два многотокенных
упоминания. До bindings и после одного witness оба отказаны; 2/2
после второго witness дали правильную inferred trajectory, independent
oracle ≤1e-10. 4/4 prefix/trailing false candidate не достигли A/B
trajectory благодаря independent observed lexical span binding; unrelated
факт не нарушил исходный результат. Независимый конфликт другой
identity блокировал 2/2, после отзыва конфликтующего источника 2/2
восстановлены; при отзыве исходного одного witness снова отказ.
2/2 exact archived restore, false recomputed role identity и replay
source-role в новое lexical view отклонены. Flat identity control parity.
Отрицательная/absent actual fact консервативно не выдаёт trajectory.

**Граница:** source-to-view и исходные semantic affordance observations
синтетически объявлены внешним поставщиком; это не автоматическое
заземление всех имён или открытый semantic parser. Native physiology
не менялась. Следующая проверка — изолированный frozen dendritic/spike
causal read M-only с одинаковым cue/Θ/initial state, не прямой MESH/logit
инъекцией; отдельно считать физические события и негативные controls.

Reproduce:
```bash
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.orange_morphogenesis.test_predicate_span experiments.knowledge_core_unification.orange_morphogenesis.test_mention_grounding -v
python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_predicate_span --assets <GPT2-root> --out m12.json
python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_mention_grounding --assets <GPT2-root> --out m13.json
```
