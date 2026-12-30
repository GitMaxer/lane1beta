# V19 — причинная локализация первого собственного CA3 cue, без замены trace

**Исходная фактическая мотивация.** Независимый G11-hidden seed4051 завершился strict PASS: source_cue 24/32, stock9/key12/shared sham16; held 18/24 против 5/9/12. Фиксированный source key включает supplied observed role/ref, скрытый badge в teacher отдельно. У всех 32 source_cue post есть действительный собственный уникальный CA3 row и native_selected_source_row. Все шесть ключей строк 0,1,3,4,6,7 корректны во всех четырёх strata; строки 2 и 5 обе принадлежат **Simon** (sender и recipient, один скрытый badge pearl). Они дают 0/4 каждая; на train target в обеих rank2, margin -0.149923 и -0.013031, первые победители различны. Следовательно, это не доказательство чисто ролевого дефекта, вероятна слабая экспрессия конкретного приобретённого значения; выбор тестов не должен стать результатозависимым. Разделяем same-ref роль и same-role другой ref. Не утверждаем выученную грамматику: грамматика role/ref дана извне.

## Механизм

Нативный Flat._language_apical_cue(ctx,pos=0) возвращает сам вектор выбранного собственного CA3 полюса. pos>0 возвращает get_vec64(trace[pos-1]), что может кодировать teacher-associated content, поэтому **ни одного изменения pos>0**. Не передаём чужой trace, не читаем его токены (opaque hash для доказательства неизменности), не подменяем ctx, row, prefix, response, score, W или native authority.

RoleBank требует восемь собственных singleton ключей train role/ref, actual relation_write и unique trace receipt каждой строки, точный current role bank/owner/thread, actual raw source parser, совпадающий ref. Для каждого заранее выбранного ключа (не только успешного) сравниваем в одном собственном native read:
1. own: исходный нативный cue без изменения.
2. opposite_role_same_ref: поворот исходного вектора на 0.35rad к нормализованной касательной actual source pole другой роли того же ref.
3. nonrole_same_role_other_ref: та же доза угла/нормы к actual source pole той же роли другого ref из первоначальной train пары.
4. orthogonal_sham: равноугловой вектор, ортогональный собственному и обеим source касательным, детерминированный без ответа.

Это не замена retrieval: до начала интервенции обычный G11 scope обязан подготовить и реально извлечь текущий собственный unique row; исходный cue обязан байт-в-байт совпасть с ним. Другой полюс используется только как 64D геометрическое направление, не получает право на чтение своего эпизода. Нативный SWR code должен реально потребить возвращённую геометрию, если оригинальный code route активен (без фальсификации при fallback); actual native temporal-transmit output→presented_input→physical tick input→SLL read→committed 50,257 FP32 score независимо связывается. Отдельно факт code consumption, fallback, full score/winner, eventfulness; не считаем сближение с вектором доказательством выражения знания.

## Проспективный нативный запуск (закрыт)

run_role_trace_v19.py реализует фиксированное воспроизведение exposed 4051 source-arm, exact донор/исходники/исторический terminal, 72 неизменных обычных native урока, 720 ticks. Дальше только один фактический owner/writer-frozen boundary; требуем точные исторические W и физические полюса, own-arm exact actual baseline score/decision, а не разные отдельно обученные arms. Current raw owner/W/clock/lease/CA3 trace exact rollback каждого вызова и исходного owner в конце. Проверяем 8 train role/ref ключей × 4 варианта; заранее фиксированная опция ещё 8 source-disjoint both формы × 4. Никакой label в geometry, независимая scoring truth только после нативного чтения; никаких улучшений/репликационной эффективности на exposed seed.

Открытие runner запрещено до separately pinned независимой скрытой роли/источника репликации и owner slot. APPROVED_INDEPENDENT_REPLICATION пуст, explicit --run-probe также отказывается. Независимая репликация может быть отрицательной; никаких автоматически выданных полномочий. Native owner не создан, сохранение позиций/телеметрии подтверждено только компонентными тестами.

## Проверка
4/4 owner-free: настоящие native CA3 bank imprint/register unique trace, native Flat first apical cue, native Readout.apical_episode_code и actual bypass temporal method в изолированной фикстуре. При перестановке teacher trace labels геометрия побайтно одинакова; current ctx остаётся свой; pos1 полностью stock; неверные source/foreign/stale/ctx отказываются; отдельный synthetic cap-join fixture выявляет чужой physical pin и подтверждает independent score winner. Это НЕ actual full native owner causal result. Preflight 8 train + 8 held fixed sources, четыре modes, донор actual strict PASS, activation false. 
