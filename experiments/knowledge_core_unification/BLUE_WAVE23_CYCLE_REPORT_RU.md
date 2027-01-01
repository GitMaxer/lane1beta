# BLUE Wave23 — автономный час: локальные знания, геометрия пути и причины потери нативной доступности

Окно: 31.12.2026 19:07:17–20:07:17 UTC. CPU, torch 2.9.1+cpu; GPU/T4 недоступен. Все изменения — multidimensional-blue; main, Orange и master-checkpoints не изменены. Общий multidimensional сверялся и синхронизирован трижды, последний HMT8 shared 007e5ec91ee5a80213524bcca7e750bffed5706d. Native эксперименты pinned к исходному runtime, HMT8 добавляет отдельные optional файлы.

**29 740 проверенных физических тактов CPU** (включены только записанные завершённые training waves / physical rollouts, а не незаписанные остановленные прогоны или detached математика).

## 1. Изменяемое M и локальный epistemic state
На 11801, один frozen native owner, одновременно revised mixed и revised confident в одном контексте: 8/12 content+EOS против 0/12 baseline, nearest/wrong 1/12, context-only 6/12 (все mixed "unknown", зато 5/6 ложный unknown на защищённых). 42/42 непричастных физических receipt hashes точны, M2 54/54 восстановлены. Независимые source/HELD witnesses; source-aware прежний физический зарезервированный навык, не автономное создание новой физической связи.
Свежий 11807 — независимый нативный владелец, ограниченный доступностью второй позиции. M0: 47/54 content, но только 10/54 natural EOS; 54/54 first event, лишь 10/54 second event. В source-qualified + local-state + CAL-certified historical bank получено 7/12 полных изменённых ответов против 0/12: 5/6 newly unknown и 2/6 rotated, 42/42 protected exact. Global certified 5/12, local certified 7/12; context-certified 5/12, но 6/6 ложный unknown на защищённых. Local state without native competency certification 0/12 complete несмотря на 8/12 content. Это независимое подтверждение принципа, с более строгой квалификацией донора; не один и тот же алгоритм во всех owners. Параметр local source threshold сам по себе не является доказательством native обучения:
- M0: 10/54 exact+EOS, 47/54 content; changed content 10/12, changed exact 2, protected same-context physical parity 6/6.
- M1: 8/54 exact+EOS, 39/54 content; changed content 2/12, changed exact 0, protected same-context physical parity 6/6.
- qualified: 8/54 exact+EOS, 43/54 content; changed content 6/12, changed exact 0, protected same-context physical parity 6/6.
- local_certified: 15/54 exact+EOS, 45/54 content; changed content 8/12, changed exact 7, protected same-context physical parity 6/6.
- qualified_certified: 7/18 exact+EOS, 12/18 content; changed content 6/12, changed exact 5, protected same-context physical parity 6/6.
- context_certified: 5/18 exact+EOS, 6/18 content; changed content 6/12, changed exact 5, protected same-context physical parity 0/6.
- local_state: 2/18 exact+EOS, 14/18 content; changed content 8/12, changed exact 0, protected same-context physical parity 6/6.
- nearest: 2/18 exact+EOS, 9/18 content; changed content 3/12, changed exact 0, protected same-context physical parity 6/6.
- context_only: 0/18 exact+EOS, 6/18 content; changed content 6/12, changed exact 0, protected same-context physical parity 0/6.
Статус данного прогона: остановлен по дедлайну после 7 repair arms; 4500 записанных тактов. Wrong_state/local_cal и M2 этого владельца не завершены; M2 точность относится только к 11801. Если native skill не квалифицирован natural EOS, его нельзя подставлять в certified bank как готовый навык.
3 свежих source-only seed: 18/18 exact lease, 486/486 exact batch vs direct, 126/126 protected rows, 162/162 semantic restore, 18/18 negative refusals. Медиана compile 30.41×, batch query 26.48×; сильный прямой typed count эквивалентен, не HDC superiority. При реально провалившемся context guard 10/10 неизменённых prior local witnesses разрешены, 30/30 изменённых и 5/5 same-value/no-op revisions отказаны, 15/15 stale/forged отказов. 2 fresh lineage-проверки. Path-dependent chart qualification 11827 отделена от direct observed tuple inference; 27/27 restore в direct criterion на двух seed, но refusal сохраняется.

## 2. Геометрия на действительных CA3 строках
Антисимметричная wedge geometry (A⊗B−B⊗A) в 64D: 251/288 против weighted 88/288 на 11801; 616/648 против weighted143/648 и role-block581/648 на трёх других historical native owners, factorized 128D lookup 648/648. Walsh separable determinant — на четырёх owners matched-angle clean 549/594 vs dense wedge 548/594, injected-noise .25: 483/594 vs 464/594. Leading projection arithmetic значительно ниже; batch CPU measured median dense/Walsh ~5.07× при 396–486 парах, но одиночная dense быстрее. Transactional verification ~27.86× naive per-request cache и ~2.49× отдельные direct calls при 64×16 pairs, близко к оптимальному merged direct (1.04×), exact parity. Это отдельные detached source/physical row computations, не native decoder acceleration.
Существенное уточнение M-locality: монолитная wedge на фиксированном probe сохраняет 648/693 ранее правильных фактически неизменённых operands; Walsh 612/655. Независимые 8D PCA role blocks + 48D bridge в 64D дают 828/828 retention, 936/936 неизменных block hashes, 648/648 M2 restore; 544/648 joint state classification против wedge457/648. 72 source-missed factual changes учтены отдельно; 94 same donor pairs без directional bridge. CAL выбирает 8/12 D PCA, не жёсткий размер. Accuracy/factorized readout сравнены в detached assay, не доказательство нативного речи/семантики.

## 3. Нативное выражение, CA3 path и тормозящее ограничение
11831: 7/27 CAL, 2/18 source/CAL-qualified пары. 10 завершённых native order arms, 0 полных two-token высказываний. Два qualified AB↔BA сравнения имеют exact same motor/L5/SON & symmetric mesh query, exact обратные physical input hashes; 2/2 first full score SHA отличаются, 0/2 argmax изменился. Motor-only contrast ≈двойная разница margin. Позиционные AZ/ZB/BZ/ZA не успели до watchdog, не считаем. Отдельно actual HMT4 full-vocab 4/4 raw sweep rollback and roundtrip, 0/4 bracketed threshold, 16 subthreshold samples; 296 ticks. HMT4–7 36/36 и upstream guard 4/4, собственные mechanical tests 6/6, HMT8 7/7 (включая actual six-tick native test). 53/53 проверок, механические и native-backed отдельно.
Малая population 2×64 11839: 0/27 twice, сначала immediate EOS, затем 22/27 no_mesh_event. Coincidence 2×64 отказала по реальному shape contract до тактов. Отдельный minimum legal coincidence 11839, другой codebook: 14/27 independently acquired CAL, все состояния, 27 source-compatible donor routes. 48/48 identical prep/motor/common query и equal 720 training ticks в каждом из weighted/wedge/symmetric/Walsh, после joint-credit все 18/18 queries и 17/17 CAL retention fixtures no_mesh_event в каждой ветви. 0/14 old skill expression, все 4 arms exact initial restore, без CA3 writes. Разная W-dose, универсального превосходства wedge не доказано. Это common physical availability collapse, не доказательство уничтожения W.

## 4. Причинная физиология и пейсинг
### joint_metabolic11839.json: complete, 3448 проверенных тактов
Pre-joint CAL 14/27; effective zone release 0.40141, phase awake.
- Joint wave 1: 360 training ticks; effective release 0.38062, global ADO 0.17859, fast theta offset 0.32753 mV.
  - stock: single exact+EOS 0/5, first event 0, second event 0; joint exact 0/3, EOS 0.
  - ado: single exact+EOS 0/5, first event 5, second event 0; joint exact 0/3, EOS 1.
  - energy: single exact+EOS 5/5, first event 5, second event 5; joint exact 0/3, EOS 3.
  - both: single exact+EOS 5/5, first event 5, second event 5; joint exact 0/3, EOS 3.
  - global_ado: single exact+EOS 0/5, first event 0, second event 0; joint exact 0/3, EOS 0.
  - zone_ado: single exact+EOS 0/5, first event 5, second event 0; joint exact 0/3, EOS 0.
  - global_lactate: single exact+EOS 0/5, first event 0, second event 0; joint exact 0/3, EOS 0.
  - zone_atp: single exact+EOS 5/5, first event 5, second event 5; joint exact 0/3, EOS 3.
  - rest64: single exact+EOS 0/5, first event 5, second event 0; joint exact 0/3, EOS 0.
### joint_recovery11839.json: complete, 3269 проверенных тактов
Pre-joint CAL 14/27; effective zone release 0.40141, phase awake.
- Joint wave 1: 360 training ticks; effective release 0.38062, global ADO 0.17859, fast theta offset 0.32753 mV.
  - stock: single exact+EOS 0/5, first event 0, second event 0; joint exact 0/3, EOS 0.
  - theta_release: single exact+EOS 0/5, first event 1, second event 0; joint exact 0/3, EOS 0.
  - metabolic: single exact+EOS 5/5, first event 5, second event 5; joint exact 0/3, EOS 3.
  - extra_window: single exact+EOS 0/5, first event 5, second event 0; joint exact 0/3, EOS 0.
- Joint wave 2: 360 training ticks; effective release 0.37226, global ADO 0.20979, fast theta offset 0.52482 mV.
  - stock: single exact+EOS 0/5, first event 0, second event 0; joint exact 0/3, EOS 0.
  - theta_release: single exact+EOS 0/5, first event 0, second event 0; joint exact 0/3, EOS 0.
  - metabolic: single exact+EOS 0/5, first event 5, second event 0; joint exact 0/3, EOS 3.
  - extra_window: single exact+EOS 0/5, first event 0, second event 0; joint exact 0/3, EOS 0.
Свежий recovery после первой 24-lesson wave: observed pre-joint metabolic ATP/ADO/lactate suffices 5/5 old content+EOS at fixed learned W (stock0/5); native theta release и дополнительное окно не восстанавливают natural EOS. После 48 lessons metabolic возвращает first event 5/5 и 4/5 content, но второго события нет. Следовательно, доступность и приобретение/continuation — разные компоненты; не исправлять выдачей EOS извне. Возвращение наблюдённой physiology — diagnostic counterfactual, не включённая постоянная политика.
**Причинный factorial на новом disposable owner той же source initialization:** восстановление только измеренной pre-joint zone ATP достаточно для 5/5 exact+EOS; combined energy/both также 5/5. Zone ADO одна восстанавливает 5/5 первых правильных content tokens, но 0/5 EOS. Global ADO и global lactate сами по себе не восстанавливают first events. Реальные 64 blank ticks сохранили W/CA3, но дали лишь первый content, без EOS; zone ATP после такого rest не выросла. Уровень zone ATP изменился примерно на 1%, так что доступность оказывается порогово чувствительной к локальной энергетике; не утверждаем уникальную причину всех ошибок организма.
### Bounded microburst pacing: complete, 2159 тактов
CAL 14/27, observed release floor 0.3926636018139268, guard rollback + actual native no forced chemistry.
- Burst 0: actual 45 ticks, guard 0/3, release 0.39668614591491586, accepted False, rollback True.
Accepted lessons 0; retained old 14/14; final joint not measured.
Paced микроволна всего из трёх joint уроков: actual 45 ticks, release .39669 выше допустимого floor .39266, однако CAL guard 0/3. Atomic full-owner rollback точен, все 14/14 ранее приобретённых одиночных навыков восстановлены. Принято 0 joint уроков: защита рабочая, новое обучение пока не продвинулось. Одного абсолютного энергетического порога недостаточно, необходим actual CAL/continuation guard.

## 5. Ledger, границы и воспроизводимость
Суммарный tick ledger (сохранённые отдельные run receipts; незаписанные частичные native windows исключены):
- selective 11801 geometry: 4104 ticks, status complete.
- selective 11807 geometry: 4500 ticks, status evaluation.
- ordered 11831 : 3830 ticks, status evaluation.
- path_pilots 11839 coincidence: 1858 ticks, status complete.
- path_pilots 11839 population: 2484 ticks, status complete.
- pair_learning 11839 : 3792 ticks, status complete.
- hmt4 11831 : 296 ticks, status complete.
- recovery joint_metabolic11839.json : 3448 ticks, status complete.
- recovery joint_recovery11839.json : 3269 ticks, status complete.
- paced 11839 : 2159 ticks, status complete.
Source-only и detached geometry trials: 0 native ticks. Seed 11839 использован повторно для разных свежих владельцев и отдельно population/coincedence; не считаем seed-independent репликацию там, где различается только текущий run.
HMT8 independent direct regression: ---------------------------------------------------------------------- / Ran 7 tests in 9.625s /  / OK
Ask to Test #22: 91 комментарий, новых запросов при проверках нет. Основной runtime и защищённые master checkpoints не изменены. Исследовательские артефакты только Blue; предложения интеграции остаются opt-in до native held + retention gate.
Подробнее: WAVE23_SOURCE_AUTHORITY_RU.md, WAVE23_ORDERED_WALSH_RU.md, WAVE23_NATIVE_HMT4_RU.md, WAVE23_ROLE_LOCAL_RU.md, WAVE23_PAIR_NATIVE_RU.md, WAVE23_METABOLIC_RECOVERY_RU.md, WAVE23_ATP_AND_PACING_RU.md. Reproducer: analyze_wave23.py; raw manifest wave23_final_manifest.json; final summary wave23_final_summary.json.xz.
