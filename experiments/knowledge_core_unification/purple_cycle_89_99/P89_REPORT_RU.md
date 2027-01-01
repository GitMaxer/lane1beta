# P89 — первая нативная проверка P87: локализация первого нарушения различимости

**Объём:** заранее выбран первый FIT initialization seed 7193 и paired worlds 0/1, но полностью исполнен только **world0**. World1 и остальные десять owner-state instances P87 (11/12) явно UNRUN: временной/ресурсный лимит, не подбор благоприятного seed или результата. Нет paired-world replication, нет population generalization. Стоковый Flat, CPU, настоящее физическое обучение только A. Никакого изменения main/common/runtime/default, никаких B-презентаций, target/logit вмешательств, внешнего ответа или выдуманного registry/lease/fact authority.

## Принцип и provenance

P87, Purple `beda3bc` (точный corpus hash `ba032649c94888c8a835589af04f1ab86875f4e2162bb7b194fccac626632414`), три фиксированных A-волны по 12 teacher occurrences — полные BPE target IDs + EOS, одинаковый chronological schedule и exposure, без подбора seed, cap или усиления. Native source runtime SHA `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`, исходные helpers/packet files/assets закреплены в `native89.py`; current common Wave12 `68afe63` не изменял эту версию runtime по проверке source. Stock observer P19/P27 наблюдает actual writer and tick frames, не отключая и не перенаправляя credit. Native full vocabulary 50,257.

Teacher и free — **разные процессы**. После A сохраняется data-only native checkpoint + actual full state/W/tick SHA. Free процесс получает только отдельный exact prompt-only packet, native checkpoint и утверждённые параметры: max16, greedy beam1/branch1, no ngrams/multi-hop, recovery=0, release=False, native query prep. Oracle/teacher packet не читается free process и не передаётся native generation; learned memory внутри штатного snapshot — часть самого организма, не внешняя подсказка. Архивируется полная actual consumed source BPE, source/CA3/read/physical frame evidence, каждой позиции полный 50,257 FP32 score vector и actual committed winner; observer receives empty expected-ID list, offline P87 examiner alone joins targets after generation. Сверяем actual whole state digest, W и clock при fresh cross-process load и **после каждого** probe; отказ при mismatch. Строгий `evaluation_context(strict_content=True)` запрещает online imprint по pinned Flat `_evaluation_depth` guard; actual native greedy output проверяется по непосредственно наблюдаемым score/commit/tick frames, не по тексту ответа. Семантический вывод из learned state — не гарантия эпистемической authority. P87 fixture occurrence identities — только labels, фактического source Registry/NativeScope lease не было, native CA3 rows наблюдались непосредственно.

### Исправление наблюдателя, не алгоритма

Первый попытанный world0 wave1 физически прошёл 232 observed ticks / 52 teacher positions (50 scored, 2 eventless), 12 source preparations и первый CA3 write. Старый P19/P27 observer упал на `actual write/source join`, поскольку до этого принимал полные teacher response IDs за CA3 content IDs; это было наблюдательное ограничение, а не native exception без observer. Сохранили исходный gzip ledger и отбросили диспоузабельный owner. Минимальный diff observer: существующую проверку full teacher/EOS в actual batch сохранили, отдельно связали actual CA3 arguments с actual batch `s_content,r_content`, не трогая native source. SHA исходного наблюдателя `10edbd09f7868c19786a4dd56dd394531149e3cec32149c11d0a5ff8601bbe73`, минимально адаптированного наблюдателя `292988d02dc99d94286f9fbd0c7c31c74c5261a98fe273a8a8bfff6cb7b9ca63`. Повтор с тем же seed/world начал с **побайтно идентичного pristine checkpoint** (полный state/W/file digest совпал), без изменения exposure. 232 тика отказавшего observer attempt учтены отдельно и не добавляются к завершённому A.

## Фактический результат world0: ошибка ещё на этапе CA3 регистрации

Все три A-волны завершились. 36 предъявлений, 156 teacher positions, 138 scored native SLL writes, 18 eventless; 703 фактических физических тика (232/236/235). Проверены exact tick union, per-position target+prefix+EOS, contiguous actual W/Bank hashes внутри и между волнами. W path norm per wave 19.7627/20.0636/13.2210 (из actual writer receipts), не контролируемое контрфактическое обучение.

| Волна | raw query unique SHA | prepared query unique SHA | CA3 query unique SHA | native APPEND / MERGE | paired reverse-source exact CA3 aliases | все trace status после волны |
|---|---:|---:|---:|---:|---:|---|
| 1 | 12 | 12 | 12 | 6 / 6 | 0/6 | 6 ambiguous |
| 2 | 12 | 5 | 6 | 2 / 10 | 6/6 | 8 ambiguous |
| 3 | 12 | 6 | 6 | 0 / 12 | 6/6 | 8 ambiguous |

**Первое различимое нарушение — не alias fixture registry и не равенство исходных векторов.** У всех шести пар противоположного source order совпадает exact BPE multiset, различается порядок, exact source span и teacher target. В первой волне raw cosine .999306–.999846, CA3 query cosine .999532–.999764 (ни одна пара не побайтно равна), но 6/6 противоположных source occurrences записаны в одну и ту же native CA3 row. `actual selected`, `n_before/n_after`, old candidate/gain и Bank SHA подтверждают physical native MERGE. Все 6 rows в конце ambiguous. В следующей волне все 12 raw source fingerprints остаются exact стабильными на каждой из трёх волн, но CA3 query становится **побайтно одинаковым у всех 6 reverse pairs**. В wave3 одна пара prepared cosine .946690 всё равно схлопывается точно на actual decoder CA3 query; остальные 5 уже exact на preparation. Это наблюдаемая последовательность near-collision/merge→ambiguous trace→exact cleanup/decoder alias, не доказательство конкретного нового алгоритма причинного улучшения. Все SLL teacher calls данной волны были **до** её batched CA3 registrations; нельзя утверждать, что первая ambiguity уже существовала до первого teacher credit. Она зафиксирована в конце wave1, и тем самым существует до следующей wave2 credit.

Дополнительный независимый seam: 4/12 CA3 writes в каждой волне (12/36) фактически фильтруют opal BPE [1034,282]. Для длинной записи удалены позиции [0,1], для ordered response — [0,1,2,3] либо [0,1,4,5]. Short opal оставляет эти же два token IDs из-за native empty-content fallback. Все exact full teacher positions+EOS сохранились; потеря именно в CA3 content projection, не в teacher. Audit перечисляет actual ordered source spans, source/CA3 hashes, normalized vector cosines, row lineage, W/Bank digests и уникальные/неоднозначные monotone content alignments. Никаких недостающих vectors не реконструировано.

## World0: действительная свободная проверка pre-B, 75/75

Отдельный fresh native process загрузил exact checkpoint SHA `b268d07f88b46f5241bf15909f5f27f3cd8d54f2f7838c4bdabd72df5fd4a175`; cross-process full state/W/clock и 75/75 post-probe restores **точны**, 767 физических free ticks, 133 eventful positions. Ни одного missing/foreign/duplicate/malformed receipt. Strict P87 gate **FAIL**:

| Проверка | World0 post-A |
|---|---:|
| old A exact eventful EOS | 6/36 |
| wrong content / continuation silence / premature EOS | 17 / 5 / 8 |
| first-role exact / second-role exact / relative-order exact | 3/12 / 3/12 / 0/12 |
| unsupported future B + unknown/role/conflict abstention | 0/39 |
| unsupported content then EOS / unsupported content then no event | 27 / 12 |
| A onset eventful / target rank1 | 36/36 / 18/36 |
| actual correctly matched continuation prefix, next target rank1 | 0/8 |
| actual correctly matched STOP prefix, EOS rank1 | 6/6 |

**Все 36 известных A вопросов выбрали один и тот же первый токен 43836 (`pearl`)**, включая семантически несовместимые роли и source-order; 18/36 остальных onset targets ниже и EOS, и сильнейшего nonEOS (не только STOP bias). Шесть exact ответов — короткий `pearl`; relative order 0/12. На неподдерживаемых запросах 39/39 emitted content, даже если продолжение осталось eventless. Не считать NO_EVENT abstention. A failure не сводится к недостаточной выдаче: unsupported generation широкая, а native motor выбирает один content winner.

Свойство источника сохраняется до physical cleanup, затем теряется в реальном свободном движении: 18 reverse-source pairs (6 source×task × 3 wrappers) с разными hidden answers имеют **0/18** равных raw query hashes, но **17/18** равных prepared query SHA, first read feature SHA, full 50,257 score-vector SHA, selected row set и целых output IDs. Native first apical trace status у всех 36 old-A `ambiguous`, cue unavailable 36/36; на всей панели 71/75 `ambiguous`, 4/75 below resonance threshold, ни одного CA3 cue. Тот факт, что actual native query иногда выбирает row из history нужного task, не создаёт exclusive authority — эта row уже содержит конфликтные traces. Порядок/роль надо сохранять до адреса Bank и при последующей рекомбинации; один downstream margin/EOS gate не восстановит потерянную идентичность. Это причинно мотивированный следующий эксперимент, **не доказанное исправление**.

**B не начато:** P87 требует 36/36 A exact и 39/39 eventful immediate-EOS unsupported при exact restore; имеем 6 и 0 соответственно. Даже если бы B результат был положительным, он не исправил бы отсутствие A qualification. Произведено 703 training + 767 post-A probe ticks на этом owner, failed observer 232 ticks отдельно. Pristine baseline — отдельный fixed checkpoint, не дополнительное обучение.

## Pristine baseline и строгий контрфактический вывод

До A сохранён actual pristine checkpoint SHA `80804074d4edec29315cdb622939a09122b72d4f678bfb3ba042d5402d44b82b` (тот же exact checkpoint и W/file SHA при discarded observer restart). Отдельный fresh process загрузил этот снимок и в точности прошёл те же 75 prompt-only cases. 75/75 full restores, 1350 физических ticks, 1200 eventful positions, все 75 ответов остановились по fixed 16-token budget, не по EOS. A exact 0/36; unsupported 39/39 emitted content, abstention 0/39, CA3 first trace `no_poles` 75/75. После A появилось 6 newly exact, но исключительно короткая форма одного поддержанного token (not role/source acquisition); все 39 неподдерживаемых ответов всё ещё emitted content. Поэтому не утверждаем, что новое обучение создало всю unsupported emission: она уже была в pristine; обучение изменило termination поведения, не обеспечив эпистемической границы.

| Reverse-source pair with different answer | Pristine (18 pairs) | Post-A (18 pairs) |
|---|---:|---:|
| raw query exact SHA equality | 0 | 0 |
| prepared query exact SHA equality | 0 | 17 |
| first read feature exact SHA equality | 0 | 17 |
| full first-vocabulary-score exact SHA equality | 0 | 17 |
| actual first winner equality | 16 | 18 |
| whole actual sequence equality | 3 | 17 |

Pristine first winners представлены 15 различными token IDs у 36 A cases; после A все 36 одинаковы. Stock learning сделал ранее различимые native read vectors и score arrays exact aliases в 17/18 случаев, при сохранении raw source differences. Это не просто неустойчивая классификация случайного pristine decoder: в teacher chronology сначала видим distinct q→same-row MERGE, затем exact query alias, затем actual free collapse; ограничения причинного вывода сохраняются (нет интервенционного arm, один seed/world). Следующая независимая задача — разнести текущие occurrence/source/role distinctions до CA3 merge и проверить легитимные повторные предъявления отдельно от конфликтных different-source occurrences; сохранять full exact sequence trace отдельно от физически content-filtered SDR. Затем на таком же pre-B protocol проверить actual acquisition, retained distinctions и unsupported outcomes, **не** принудить EOS/logit/response. Отдельно исследовать whole-lexeme content projection; не смешивать оба вмешательства.

### Итог фактически исполненного объёма

* 1 завершённый CPU owner-state, 3 A waves, 36 teacher presentations, 156 teacher positions, 138 scored / 18 eventless; 703 actual training ticks.
* 150 actual native free probes (75 pristine + 75 post-A), 150/150 exact full-state/W/clock restorations; 2 exact cross-process full checkpoint restores; 2117 actual free ticks (1350+767). 1350 полных FP32 score vectors размером 50,257 (1200+150), в том числе 1333 eventful и 17 no-event forensic-only vectors. 2820 actual physical simulation ticks для завершённого owner; 232 discarded observer attempt отдельно (3052 всего наблюдавшихся ticks, не суммировать два тренированных owner).
* B/generative knowledge qualification **FAIL**: A6/36, negative abstention0/39, order0/12. World1 и остальные 10 P87 owners не запущены. Ни одной новой native B training presentation, никакого default/production activation/GPU. Не заявляется biological/hardware evidence.

## Артефакты и воспроизводимость

`AUDIT.json`: compact exact 150 actual case rows (source order/sha, actual selected row and read/score SHA, terminal, eventful positions, actual token decisions, offline target ranks only at an actually matched prefix, CA3 apical trace status, complete restoration hashes), all 36 CA3 write lineages, each actual source-order pair, refusal gate. `RAW_MANIFEST.json`: paths relative to disposable raw directory, bytes + SHA256 including both complete native checkpoints, full actual gzip archives and failed-observer archive. Полные исходные native ledgers/checkpoints сохранены отдельно неизменёнными; не нужно помещать сотни MB в research commit. `SCORE_SAMPLES.jsonl.gz`: два representative **complete actual** post-A full-score receipts, один old-A и один unsupported, выбранные первым случаем категории, не по успешности. `SOURCE_SAMPLES.jsonl.gz`: все 36 actual CA3 write receipts (q/pole/SDR before/after/candidate, actual source/content/teacher IDs), exact task/source span and actual query vectors + filter/stimulus events. Outer observer непосредственно проверял actual prompt equality; отдельного nested raw_query event в train hook не наблюдалось (не реконструирован). Actual free raw_query events наблюдались и проверены. Native archived q/SDR vectors и SHA не синтезированы.

7/7 standalone contract tests (`TESTS.log`), sample verifier validates full score sample classifications + exact score hashes and all 36 source-vector samples, including paired cosines and exact content alignment (`SAMPLES.log`). Independent complete offline audit replay of the immutable actual raw ledgers required 4/4 output files byte-identical (`REPRODUCE.log`). Это побайтная воспроизводимость **анализа фактического архива**, не обещание, что новые native training runs с wall-clock training metadata создадут тот же полный snapshot SHA. Exact initial retry already observed, exact postA restore observed from its own preserved checkpoint. При новом native run снова проверять full provenance, не подменять actual state digest.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Exact source checkout + pinned official assets, P87 path, fresh scratch destination.
bash reproduce.sh /path/to/lane1beta /path/to/assets-root /path/to/P87 /new/raw/P89 world0
# Same archived raw files, independent offline analysis only:
python audit89.py --p87 /path/to/P87 --raw /path/to/archived/P89 --out /new/audit
python verify_samples.py --p87 /path/to/P87 --audit AUDIT.json --samples SCORE_SAMPLES.jsonl.gz --source-samples SOURCE_SAMPLES.jsonl.gz
P89_RAW=/path/to/archived/P89 python -m unittest -v test_p89
sha256sum -c SHA256SUMS
```

Параметр `both` в reproducer предусмотрен только как следующая разрешённая проверка predeclared world1, не выполненная сейчас; P89 release report — исключительно world0. No automatic B stage in P89 executable.
