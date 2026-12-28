# V624 — конкурентная локальная пластичность двух столбцов

**Итог:** на seed 6091 согласованное усиление target и подавление реального rival впервые после V622 даёт **5/18 новых B с сохранением 12/12 A** после mixed replay. На seed 6093 результат не воспроизвёлся (0/18 B и 7/12 A). Это положительный частичный сигнал, но не допуск к production. Выявлен проверяемый следующий барьер — переключение сильнейшего конкурента.

## 1. Математическая модель и контроль

На каждом scored CONTINUE teacher-event реальное полное предсказание даёт target y, EOS e и j=argmax_{c∉{y,e}} s_c. Защищённое пространство построено по 26 старым фактически снятым training traces X после hippocampus-only B. При d=(I−QQᵀ)x, k=||d||², H=max(0,0.1−(s_y−s_j)), native gain g:

```
target-only : (t_y,t_j) = (min(g,H/k), 0)
rival-only  : (0, -min(g,H/k))
paired      : (+a, -a), a=min(g/sqrt(2), H/(2k))
```

Запрошенная совместная норма content displacement ≤g||d|| во всех трёх arm. EOS — прежний отдельный bounded STOP/CONTINUE credit, не входит в эту content-долю; при STOP content rival не подавляется. Каждый фактический column write сохраняет исходный cap 1.25 anchor norm, проверяет old score table в пределах 2e-6 и реальную физическую кредит-квитанцию. При провале второго write в паре восстановить предыдущие изменённые столбцы и счётчики. Только фактический сильнейший ошибочный rival может допускаться дополнительно к teacher columns; нет постоянного списка ответов, фильтра или изменения генерации. После записи вновь оценивается самый сильный rival по полному словарю. Directional cap из V622 (не free-ball retraction, ухудшившая удержание A в V623).

Два seed 6091/6093, три ветви на одном восстановленном состоянии внутри seed. Начальное A 12/12 получено V609 training-only bounded fit; B: шесть записей в native hippocampus, 51 физический тик без изменения W, до replay 0/18. B осваивается непосредственно локальным SLL credit без глобальной подгонки. Четыре B waves, затем одна mixed A/B/explicit refusal wave. Все 42 heldout prompts (12 A,18 B,12 U) независимы от train. Пустая генерация не считается отказом. Full vocab 50 257. Одинаковая физическая схема и бюджеты; для изоляции эффекта rival span не расширялся дополнительными traces в этом эксперименте.

## 2. Нативное поведение

| Seed | Метод | A /12 B1 | A /12 B4 | B /18 B4 | U /12 B4 | A /12 mixed | B /18 mixed | U /12 mixed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 6091 | Target | 12 | 12 | 0 | 0 | 12 | 0 | 0 |
| 6091 | Rival | 12 | 12 | 0 | 0 | 10 | 0 | 0 |
| 6091 | Paired | 12 | 12 | 0 | 0 | 12 | **5** | 0 |
| 6093 | Target | 12 | 12 | 0 | 0 | 12 | 0 | 0 |
| 6093 | Rival | 12 | 12 | 0 | 0 | 3 | 0 | 0 |
| 6093 | Paired | 12 | 12 | 0 | 0 | 7 | 0 | 0 |

Target повторил **точный final W hash, source-memory digest и все сохранённые результаты оценивания трёх этапов V623** на каждом seed; full owner anchor разных запусков не совпадает. Парность гарантирована внутри V624.

После B4 у всех методов 24/24 A, 0/36 B, 0/24 U. После mixed target 24/24 A и 0/36 B, rival 13/24 A и 0/36 B, paired 19/24 A и 5/36 B. Явный отказ 0/24 в каждой группе. На seed 6091 paired 5 exact B, 12 nonempty wrong и 1 learned immediate EOS. Seed 6093 paired 14 nonempty wrong, 4 immediate EOS. Не трактовать пустые ответы как отказ. Следовательно, acquisition появился только в одном seed и только после mixed; причинно не отделён вклад дополнительных B replay, A и отказных lessons. Не разрешать default.

## 3. Математический потолок и переключение конкурентов

Рассчитываем у каждого реально scored CONTINUE independent support [L_c,U_c]=[xᵀp_c−r_c||d||, xᵀp_c+r_c||d||] с p_c защищённой частью, r_c свободным радиусом, per-column cap. Для реального текущего rival:
- target-only upper = U_y − s_j;
- rival-only upper = s_y − L_j;
- paired upper = U_y − L_j.
Это full-ball upper с fp64/SVD; не exact-rational enclosure, не учитывает совместный лимит шага и дополнительные конкуренты/строки. Отрицательность учитывается с 1e-5 tolerance. Положительность не доказывает фактическое обучение или feasibility общего multiclass margin.

На 56 CONTINUE events target-control после B4:
- target-only upper отрицателен у **16/56**;
- rival-only upper отрицателен у **10/56**;
- paired upper не отрицателен **0/56**, минимум 0.9161, включая все 16 target-negative events (также выше 0.1).
Во всех трёх arm на 168 cumulative B4 CONTINUE events и 552 cumulative mixed CONTINUE events pair upper остаётся положительным. Это снимает именно обнаруженный локальный двухколоночный потолок, не полный multiclass барьер.

**Смена сильнейшего конкурента.** После фактической записи сравнили приблизительно восстановленный margin относительно исходного rival (actual signed directional step и k) с непосредственно проверенным после write margin всех content competitors. Разница >1e-5 указывает на то, что другой токен стал сильнее исходного rival (учтена погрешность float32). Это численная диагностика, не отдельно записанная identity нового rival.

| Arm | Switch estimate B4, оба seed | Switch estimate mixed, оба seed | Медиана actual full content margin после mixed (6091 / 6093) |
|---|---:|---:|---:|
| Target | 0/56 | 0/184 | −0.708 / −0.515 |
| Rival | 55/56 | 121/184 | −0.970 / −0.813 |
| Paired | **55/56** | **139/184** | −0.444 / −0.282 |

Парная политика улучшила full post-write median content margin относительно target-only на обоих seed, но по B4 ещё ни один из 56 CONTINUE events paired не имел положительного full content margin. После mixed только два actual transitions достигли margin 0.1 снизу на seed 6093 (0 на 6091); это не напрямую предсказывает heldout поведение. Следовательно, устранение одного конкурента чаще всего раскрывает следующего, и finite replay dose и физиологическое обобщение остаются барьерами.

## 4. Сертификаты и проверка

| Seed | Метод | Max drift полного fixed old raw-score table | Колонок точно неизменны вне разрешённого множества | Actual changed column slots mixed |
|---|---|---:|---:|---:|
| 6091 | Target | 1.064e-7 | 50 238 | 109 |
| 6091 | Rival | 1.661e-7 | 50 237 | 132 |
| 6091 | Paired | 2.254e-7 | 50 237 | 210 |
| 6093 | Target | 8.414e-8 | 50 238 | 125 |
| 6093 | Rival | 8.683e-8 | 50 236 | 125 |
| 6093 | Paired | 1.424e-7 | 50 237 | 217 |

Все 1 306 682 old fixed scores на seed сохранены в установленном tolerance 2e-6, точное heldout A не гарантируется. Отличающееся число неизменных столбцов обусловлено только фактически выбранными и записанными rival вне teacher set; на каждый event проверены реальные target/EOS/rival identity и write subset, точное равенство всего W вне разрешённого множества. Source memory inventory/payload unchanged, exact owner rollback внутри seed. Все четыре archive (26×516 pre/post A) проверены по байтам, rows, labels, source W и физическим per-event receipts.

756 heldout генераций по трём этапам шести ветвей; 3 366 физических тиков replay, 825 scored updates, 918 actual local column writes (без повторного подсчёта B1/B4). 262 selected tests + 7 subtests passed, 1 warning на detached **main 4aa4290** с research overlay; CRITICALITY source gate `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. Native replay panels исполнялись на исследовательском runtime, не перепрогнаны на изменённой criticality main. При финальной сверке main независимо продвинулся до **7a30b5f**, добавив detached exact basal/fixed-rival references и тесты без изменения production-исходников. Повторно на exact detached main 7a30b5f + research overlay: **306 passed + 7 subtests**, тот же CRITICALITY source gate. Новый exact-real `fixed_rival_protected_bound.py` подтверждает ту же формулу для одной фиксированной колонки, но допускает до четырёх exact protected rows и не является строгим сертификатом для наших 26 fp64/SVD rows. Пуш только research; main не изменяли. Не полный native suite, не G3, не GPU и не оценка энергии. `verify_results.py` строит `AGGREGATE.json` из сырых данных. [Научная основа, ограничения и preregistered protocol](RESEARCH_NOTES.md).

## 5. Следующий наиболее перспективный шаг V625

**Конкурентное water-filling по активному множеству физически наблюдаемых rival scores** с тем же общим бюджетом: оптимизировать target coefficient a≥0 и rival coefficients b_i≥0, чтобы минимизировать a²+Σb_i² при a+b_i≥h_i=max(0,(s_i+m−s_y)/k). Для фиксированного активного набора b_i=max(0,h_i−a), stationary a=Σ_active h_i/(1+|active|); решить piecewise, ограничить общий displacement и per-column directional caps, проверить полный словарь. Никаких inference masking или forced answers. В дополнение к target-only, rival-only, paired, сравнить простой фиксированный top-K с active-set bounded (адаптивный K, но с заранее объявленным max writes); считать переходы к следующему competitor и actual full post-margin, пробовать matched replay dose. В отдельном парном контроле расширить старую защиту новыми **train-only** переформулировками физических traces (не оценочными входами), чтобы сохранить heldout A. Не считать положительную границу гарантией обучения. V624 даёт основания для следующей гипотезы, но не для автоматического включения.
