# Wave13 — двенадцатистадийный жизненный цикл локальных TT-законов

**Статус:** экспериментальный CPU reference на фактических HKB receipt/Atlas/Tape цепочках в синтетических независимых мирах. Ни runtime, ни main/multidimensional не изменены. Это не нативный Ziwago, не обучение Θ и не превращение прогноза в наблюдаемый факт.

## Гипотеза и правила

Wave12 доказала краткую условную коррекцию при ограниченном банке. Проверяем более длинный жизненный цикл: накопление, перекрытие, неопределённость, восстановление, глобальная смена закономерности, ABA и приобретение ранее отсутствующих источников. Цель не победа local TT любой ценой, а сохранение источника, непричастных знаний и ограниченности памяти.

- 4 KiB retained Law, включая Spec, метаданные и доказательство; ≤4 patches, ≤8 KiB совместно old/new, ≤2 MB дополнительного временного prior root. Один base TT, без рекурсивных старых Spec. Все контролируемые модели с тем же лимитом. Exact flat fit memo, nearest memo и rule — явные контролирующие кандидаты; они не получают held targets.
- Новое repack может поглотить совместимый полный срез одной оси не только в начале банка, но и **после** условного или отказного патча. Старые полностью перекрытые edits удаляются; остальные сохраняются только после численно точной проверки всех 2048 категориальных входов (включая места NaN). Не хранить старый base или дополнительные массивы наблюдений.
- Локальная область автоматически выявляется по изменённым, появившимся и исчезнувшим fit cells, максимум 2 оси; глобальная смена отлична от локальной области. Применяется независимое точное сравнение внешних receipt proofs старого и нового корней. В отличие от Wave12 strict-кандидат проверяется на точное сохранение outputs/refusal **всех** внешних категориальных ячеек, не только cal. Fit и cal разнесены источниками; cal число ≥12 в изменённой области и ≥12 ранее известных снаружи, MAE≤.008,max≤.035 для каждой защищённой области. При глобальной смене внешних ячеек нет; полноценный глобальный fit/cal gate обязателен.
- Три заранее определённых policy: strict-local; periodic-exact (full cold/warm геометрия на запланированных стадиях 2/5/8/10/11, если **точно** сохраняет внешнюю область); periodic-tolerant (абляция, допускает full только на тех же стадиях и при cal внешнем Δ≤1e-6, даже если численно точно не сохраняет весь exterior). Последняя не предлагается для внедрения при требовании exact outside. При глобальном дрейфе все выбирают допущенный full refit или отказывают. При утрате capability не использовать stale law на следующих локальных стадиях.
- Если новые действительные fit-совпадения подтверждают старый оператор и независимо cal проходит, допускается confirm-existing: ноль LS refit, **новая** capability и source proof, старый Law stale. Ни одного held источника для выбора, включая этот путь. Изменённая или неизвестная область может только явно отказать. Наблюдаемые точные HKB facts по-прежнему имеют приоритет.

## Предварительно зарегистрированные 12 стадий

Два финальных мира 276211/276213. Начальные 448 fit chains +128 independent cal; отдельные owners 192 held-prefix и 192 held-truth. 32 зарезервированные fit chains (не held) не установлены до последней стадии. Восемь локальных переходов плюс один вложенный role/context, два глобальных, приобретение. Сначала все candidates/policies определены и допущены, только затем меняется held truth. Внутренние actual source receipts изменяются, не подаются oracle labels в модели.

| Стадия | Событие | Strict-local 276211 | Strict-local 276213 |
|---|---|---|---|
| 1 | context0 drift | exact-repack | exact-repack |
| 2 | context2 drift | exact-repack | exact-repack |
| 3 | phase/context0 overlap | scope abstain (cal9) | flat-slice (cal12) |
| 4 | arbitrary context1 | scope abstain | scope abstain |
| 5 | restore context1 | exact-repack | exact-repack |
| 6 | restore nested overlap | scope abstain (cal9) | flat-slice (cal12) |
| 7 | restore context0 | exact-repack | exact-repack |
| 8 | restore context2 | exact-repack | exact-repack |
| 9 | new nested context0/role1 | scope abstain (cal10) | scope abstain (cal6) |
| 10 | global multi-core drift | full-warm | full-warm |
| 11 | global exact original-value ABA | full-warm | full-warm |
| 12 | actual acquire 32 unused fit chains | confirm-existing | confirm-existing |

## Результат замороженного финального набора

8,936 действительных операций source authority, включая 384 начальных receipt для 64 новых 3-event chains; 2 искусственных частичных неверных CAS-транзакции откатились с точной owner/tape/token/epoch identity, прежняя capability не испорчена. Independent full source tape parity по завершении каждой стадии. 2 exact semantic ABA полного источника с новой provenance/version; исходная law остаётся stale, отдельно проверен явный rebind над тем же immutable Spec. Эта исходная law (~3039 B) сохранена **только** как внешний test witness, не доступна для принятия решений policy; не включается в оперативный 4KiB cap.

| Метрика (24 стадии/политика) | Strict-local | Periodic exact | Periodic tolerant (абляция) |
|---|---:|---:|---:|
| Near-exact actual held / emitted | 4361/4361 | 4361/4361 | 4361/4361 |
| Отказов | 247 | 247 | 247 |
| Точно сохранённые внешние ячейки из 32256 | 32256 | 32256 | 26112 |
| Full refit | 4 | 4 | 8 |
| Совокупный выбранный LS-equivalent work | 12,210,192 | 12,210,192 | 20,049,264 |
| Median retained law heap | 3228 B | 3228 B | 3214 B |
| Max retained law heap | 3722 B | 3722 B | 3722 B |
| Max совместный old/new law | 5670 B | 5670 B | 5670 B |

- 4361 из 4608 actual held requests на feature8 имеют near-exact prediction (<1e-6 геометрического поля), ни одной неверной выданной гипотезы; 247 осознанных отказов. На random стадии 92/92 внутри отказано, 264/264 ранее известных внешних сохранено; дополнительные 28 внешних ранее отказных ячеек остались отказными. 9216/9216 отрицательных feature27/35 запросов без law, 1236/1236 actual независимых rule17 гипотез; rule Spec именно прежний, capability при глобальной смене source Pin явно rebind, в остальных локальных стадиях тот же объект.
- При overlap cal9 patch численно чрезвычайно точен (MAE 5.99e-9/8.50e-9), но независимый порог 12 строк не достигнут. Scope-only безопаснее, пока не появятся новые независимые evidence и cal. Nested role-cal10/6 также недостаточен; не объявлять успех даже если можно подобрать более сложную коррекцию. Восстановление полного контекста возвращает ранее отказную область после строгого допуска.
- Periodic-exact не нашёл ни одной дополнительной полной консолидации, удовлетворяющей exact exterior: выбрал тот же путь, что strict-local. Periodic-tolerant сделал 4 лишних full fit; математически небольшое изменение затронуло 6144/6144 внешних ячеек этих этапов (max Δ=1.385e-7), не дало ни одного дополнительного ответа, выбрано +64.2% LS work за median экономию 14 B. Для exact требования не подходит.
- При global multi-core drift и restore одиночный core patch действительно не переносится (cal MAE .1668–.2229), full TT выбран всеми policies, 768/768 actual held near-exact на четырёх стадиях. Глобальный режим даёт реальный выигрыш, а не механический periodic switch. После глобального restore 32 совершенно новых fit histories в каждом мире подтверждают старый Spec, 0 LS refit, новая provenance capability, 384/384 held near-exact.
- Incremental prior-root heap 19.8–774.7 KB; выбранная пара old/new 4.28–5.67 KB. Общий source/tape не дублирован в Spec. CPU HWM ~298 MB включает три одновременно сравниваемых policy и все владельцы данных, не утверждение об экономии RAM организма.
- Каждый полный fit/cal tournament с контролями: 1.31–3.10 s strict (median2.09 s; policy routes с общим идентичным старым Law используют общий tournament в эксперименте), фактические source stages 0.21–3.19 s. LS work — детерминированная стоимость выбранной процедуры, не end-to-end speedup; полный tournament перебирает несколько кандидатов. Whole-domain exact equality проверяется без held labels.

## Предварительные миры

276201/276203 (results_development.jsonl, до добавления confirm-existing и расширенной метрики exterior): дополнительно 24 стадии/9,098 actual source ops, 4,413/4,413 выданных near-exact held на каждую политику, 195 отказов. Strict и periodic exact одинаковы. Tolerant выбирает только предусмотренные schedule full, нарушает exact exterior без выигрыша held. Все 24 стадии имеют current law, две глобальные стадии успешно full-refit, source acquisition в каждом. Отдельно source rollback и semantic ABA. Эти результаты не суммируются с locked final cohort в таблице.

## Воспроизводимость

Из корня репозитория (PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1):
- python -m unittest experiments.knowledge_core_unification.purple_hkb_long_lifecycle_jan01.test_policy
- python -m experiments.knowledge_core_unification.purple_hkb_long_lifecycle_jan01.bench
- python -m experiments.knowledge_core_unification.purple_hkb_long_lifecycle_jan01.verify_results

3/3 focused regressions и интегрированный dependency suite 159/159. Дополнительная проверка scheduled-only tolerant fallback после запусков не меняет ни одного recorded policy выбора (все несовпадающие exterior только на запланированных стадиях). Все честные отрицательные результаты сохранены; никакие пороги после held не снижались.

**Вывод:** strict reactive repack плюс подтверждение новых источников без refit лучше фиксированной периодической перезаписи; full cold/warm применять тогда, когда изменилось само глобальное правило, а прежней внешней области нет, или когда доказана exact консолидация, не просто tolerantly похожее поведение. Следующий перспективный шаг — активное получение независимого fit/cal corpus в недостаточно покрытой локальной области и/или более плотная bounded representation условных edits; ни одна гипотеза не становится наблюдаемым фактом без соответствующих источников. Не включать в default runtime; нет Ziwago physical free speech, native EOS/GPU или доказательства общего архитектурного ускорения.

## Дополнительный preregistered hard-cap growth control (276221)

Отдельный 10-стадийный мир, сохраняющий несовместимые условные phase×context scopes вместо восстановления целых контекстов (stress.py, results_stress.json). 3,418 actual source operations, один частичный CAS rollback, один semantic ABA и 32 ранее не установленные fit chains.

| Этап | Результат | Retained heap |
|---|---|---:|
| 1 | local slice, 192/192 near-exact held | 3482 B |
| 2 | second incompatible slice, 192/192 | 3731 B |
| 3 | scope-only из-за cal8 (несмотря на MAE 9.27e-9), 166/192 известных | 3971 B |
| 4 | local slice numerically MAE 1.07e-8, cal21, точный exterior, **не допущен по cap**; даже scope превышает cap | law None |
| 5–7 | локальные изменения, не возобновлять stale law | law None |
| 8 | global multi-axis replacement, fresh actual full TT | 3067 B |
| 9 | global original-value ABA, full warm TT | 3067 B |
| 10 | actual acquisition, confirm-existing (0 LS refit) | 3067 B |

Full warm/cold на стадии 4 моделирует внутреннюю область приближённо (MAE .00121), но нарушает сохранность внешней области max Δ=.004001 и не допускается даже tolerant gate. Exact repack не может честно слить несовместимые области. При исчерпании бюджета ни пополнение arbitrary области, ни старый stale-bank fallback недопустимы. Независимый rule17 продолжает работать 500/500 на протяжении всех 10 стадий (global source Pin требует explicit rebind того же Spec). Feature8: 1126/1126 выданных near-exact held; 794 отказов, из них 768 за четыре этапа отсутствия current law. Глобальное изменение восстанавливает ровно 192/192 actual held нового правила и дальнейшие ABA/приобретение проходят. Это сильный отрицательный результат для универсальности 4KiB patch bank: cap должен быть сохранён, дальнейшая работа — более плотная структура либо локальное изолированное сохранение capability вне изменённого домена при строго доказанной source-completeness (без скрытого второго old Spec).

Воспроизведение: python -m experiments.knowledge_core_unification.purple_hkb_long_lifecycle_jan01.stress
