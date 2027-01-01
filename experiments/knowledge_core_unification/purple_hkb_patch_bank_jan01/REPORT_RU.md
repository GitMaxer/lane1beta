# Wave12 — bounded conditional TT correction bank

**Статус:** detached CPU research; только прогноз α высокого порядка; не замена HKB/M, не нативный Ziwago, не доказательство биологического механизма. Никаких изменений runtime/defaults/main/multidimensional. Все источники — реальные квалифицированные записи HKB в контролируемых синтетических мирах.

## Механизм

Один immutable ранга-2 TT Spec + не более 4 плоских условных поправок (не рекурсивная цепочка старых Spec). Область изменений определяется только различиями fit-коэффициентов по зарегистрированным категориальным осям. Поправка меняет один TT-core slice; при пересечении областей последний зарегистрированный patch владеет ячейкой (никакого смешивания несовместимых гипотез). Scope-abstain никогда не вызывает старый прогноз в затронутой области. Неохваченные в локальном fit категории отказываются; компактная маска поддержки хранится только при отличии от полной объявленной области. Неизменившуюся цепочку фактологических вложений TT не переписывает.

Каждая непустая область владения, включая базу, имеет независимый SHA-256 по текущим (cell, partition, alpha.hex, chain receipt proof), выведенный из source-complete tape Wave10. Вся старая область вне новой поправки сравнивается по **точному** множеству receipt proof, а не только приблизительным α. Изменение Pin при тех же значениях достаточно для отказа. Старый Law/Spec проверяется на целостность и точный прежний корень, новая capability учитывает актуальный feature version. Старый корень нужен только во время одной транзакции; не хранится в новом Law. Не внешняя подпись, а внутренний immutable receipt boundary. Изменения provenance при точном semantic ABA требуют **явной** scope-aware re-admission, не возрождают старый Law.

Композиция допускает exact consolidation совместимого префикса полных срезов одной оси: слить в base core, оставить более поздние условные/отказные поправки, если все 2048 категориальных входов воспроизводятся точно (включая места отказа). Переполненную область нельзя тихо забыть. Полностью перекрытые старые edits удаляются; новый base/patch ownership заново сертифицируется. До 4096 B на retained law включая сертификат/metadata; лимит ≤8192 B на пару old/new law; временный prior-root incremental heap ≤2 MB. Рабочий предел LS-equivalent 30M на семейство. При недопуске полного и локального кандидатов — scope-only если помещается и проходит проверку, иначе отказ всей capability. Сохранение наблюдаемых фактов обеспечивается исходным HKB.

Независимая calibration: не менее 12 изменённых и 12 ранее правильных внешних ячеек; MAE≤.008,max≤.035 для каждой проверяемой области владения отдельно, старые известные внешние α изменяются не более 1e-6 (предпочтение точному сохранению), ранее неопределённые внешние области не превращаются в прогнозы. Fit/cal источники независимы. Held truth изменяется только после выбора/допуска Spec. Полные cold/warm TT, правило, ближайшее memo и точное разреженное fit-memo проходят одинаковый gate и retained cap; точное memo на невиданных cal адресах не выдаёт прогноз (но точный наблюдаемый факт HKB остаётся авторитетом).

## Замороженные финальные испытания (после support guard)

Fresh seeds 275231/275233. Каждый: 480 fit +128 cal квалифицированных 3-event chains; отдельные 192 held-prefix/truth chains; 4 последовательные реальные source revision: context 0, context 2, subset phase∈{0,1}×context0 (пересечение первого), произвольный high-entropy context1. Итого 2116 фактических пересмотров receipt +2 source revoke +4 reacquisition/revision для ABA; independent full tape rebuild parity. Вторая траектория преднамеренно сохраняет первые два допустимых patch (а не выбирает раннюю compaction) как stress накопления.

| Этап | 275231 выбор / edits / heap | 275233 выбор / edits / heap |
|---|---|---|
| Раздельный 1 | exact compaction /0/3228 B | flat slice /1/3510 B |
| Раздельный 2 | exact compaction /0/3228 B | flat slice /2/3759 B |
| Пересечение | flat slice /1/3510 B | exact prefix compaction /1/3510 B |
| Произвольный drift | scope abstain /2/3722 B | scope abstain /2/3722 B |

* 1152/1152 held actual HKB-connected гипотез на 6 структурированных стадиях near-exact (<1e-6 поле).
* Произвольный drift: 295/295 внешних ранее правильных гипотез сохранены, 89/89 внутри отказано; предыдущий нерелевантный рандом/произвольные признаки 3072/3072 отказов. Ни один прогноз не даёт разрешения действия.
* 805/805 внешних независимых cal результатов (с учётом NaN-отказов) точно совпали с предшествующим Spec. Независимый rule17 имел исходный допуск в 1/2 мирах и 188/188 действительных held гипотез с тем же объектом capability во всех четырёх стадиях; второму миру не приписан baseline допуск.
* При отзыве поддержки последняя law становится stale; scoped refit переживает отзыв, повторное внесение создаёт тот же semantic root, но новый provenance/version; старые capability не возвращены автоматически. Явный scope-aware rebind даёт тот же output на всех held и повторно допускает только известную область. Отдельный actual HKB regression: наблюдаемый факт внутри отказной области выигрывает у law; отзыв ставит tombstone, fallback-гипотезы нет.
* Retained law heap 3228–3759 B, логический wire 1112–1260 B; дополнительный старый root 94–174 KB; совместная пара old/new law heap 4693–5693 B. Полная authority/tape не дублируется в Spec. CPU process HWM ~250 MiB включает источники, все контролируемые модели, held owners и Python, не claim экономии общего RAM.
* Local successful slice/compaction LS work 3816–8784 (считает все локальные axis candidates), full warm 1.866–1.935M для раздельных стадий, 29.71M на пересечении. Отношение LS work 220–7786×, median 233×; **не** отношение end-to-end времени. Local candidate fitting/compaction + cert/cal median 32.3 ms (при параллельной нагрузке); полный tournament со всеми контрольными fit + source receipt proof/heap 1.56–4.28 s, фактический source stage 0.30–1.10 s. Compaction exhaustive prediction equality и source scans входят в измеренное время, не LS-equivalent.
* Full cold/warm хорошо работают на двух раздельных структурах (обычный TT компактнее: 3067B), немного меняют старые α (~2–6e-8). Если точность старого оператора достаточна, full consolidation — сильный вариант по RAM. На пересечении full TT даже при 29.71M work получает inside MAE .00093/.00236, но нарушает сохранность внешней области max Δ=.0164/.0925; не допущен. При произвольном дрейфе все прогнозирующие кандидаты отказали; scope-only не превращает изменения в выдуманные факты. Full-global drift control предыдущей Wave11 остаётся аргументом в пользу полного refit, когда локальная область отсутствует.

## Отрицательные и доработочные проверки

Ранние developmental seeds 275201/203/207 (results_development.jsonl, без обязательного prefix compaction): в 2/3 мирах после третьей условной поправки retained law достигал 4047 B; четвёртая не помещалась даже как scope-abstain. Правильный результат — потеря допуска, а не выход за лимит. Поэтому exact compaction совместимого префикса была добавлена без изменения cal threshold. Fresh intermediate 275211/213/217 + 275221/223/227 (results_prior_guard.jsonl, до последней отдельной маски локального fit): все 6 выдерживают четыре стадии и отзыв/ABA; 275217 overlap с отличным α numerically (MAE 8.87e-9) **не допущен**, всего 9 независимых изменённых cal строк (<12), scope-only сохраняет остальное. Последние 3 мира дополнительно показали explicit rebind; retaining rule 2/3. Эти когорты не смешаны с двумя замороженными final seeds.

## Воспроизводимость

Из корня репозитория (PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1):
- python -m unittest experiments.knowledge_core_unification.purple_hkb_patch_bank_jan01.test_bank
- python -m experiments.knowledge_core_unification.purple_hkb_patch_bank_jan01.bench
- python -m experiments.knowledge_core_unification.purple_hkb_patch_bank_jan01.verify_results

6/6 focused tests incl compaction, shadow removal, exact source proof/rebind, unsupported local category and actual fact/tombstone in refusal scope; предыдущий общий набор зависимостей + первые 5 focused: 155/155.

**Рекомендация:** экспериментальный bounded local correction + exact compaction только для source-qualified reusable high-order law. Дальше: более сложный multi-axis residual, если доказывает независимую calibration и сохранность, или переход к явному локальному rule/abstain; не расширять кап ради прохождения. Не включать в default; нет реального Ziwago checkpoints, native free response/EOS, обучения Θ или доказательства ускорения общего организма.
