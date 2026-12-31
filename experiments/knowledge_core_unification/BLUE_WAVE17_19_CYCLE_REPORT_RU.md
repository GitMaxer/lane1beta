# Blue — итог исследовательского окна Wave17–19 (31.12.2026)

Начало с точной общей реализации Wave16: база multidimensional 635879821aae99caf09a74582ff2cbde66fcccaf, Blue sync a7ff53067e2adf660e403601cae566d7b600fb8c. Main и общая ветка не изменены. 33 416 фактических нативных тактов в завершённых и опубликованных CPU прогонах (включая 600 baseline ticks). Это не десять часов непрерывного compute: рабочее окружение прервалось, поздний native ledger неполон; финальный аудит и сохранение доступных результатов выполнены после окна. GPU в данной среде не был доступен. Оптимизации/геометрические результаты и нативное обучение разделены.

## Наиболее полезное

1. **Адаптивная геометрия M.** Wave17B overlapping learned junction: в шумном перекрывающемся мире 647/864 vs dense 594/864, held NLL −31.6%; deterministic dense выигрывает proper score. Opt-in, не универсальная замена. [Wave17B](blue_wave17_junction/). Exact joint/path/batch, source generation guard. Wave18A source revision public immutable one-view: paired refresh −48.4% без owner.revise, −20.2% с ним; exact source pins & fixed Θ; delta сверх уже оптимизированного full близок к паритету. [Wave18A](blue_wave17_revision/).
2. **Принципиально новое расширение подпространств.** FIT source 17 directional dimensions + 7 radial; с резервом 25D→26D внутри 64D. 36/36 старых представлений побитово, 18/18 новых полных признаков точное восстановление. Без reserve расширение отказалось из-за радиуса. Это detached; следующий шаг actual native frozen owner. [Wave19C](blue_wave19_context_source/FRAME_REPORT_RU.md).
3. **Приобретение typed roles.** Источник обучает role-marker associations, не фиксирует их имена заранее. 81/81 новых BPE форм, 27 новых сочетаний, 9/9 инверсий с тем же BPE-мультимножеством; 6/6 отказов ambiguous и 5/5 shuffled source. 288/288 independent source HKB GUARD на двух seed. Ограниченная локальная grammar; не заявляем освоение произвольной семантики. [Wave19A/B](blue_wave19_context_source/REPORT_RU.md).

## Нативная граница

- Phase-separated ONSET/STOP восстановила EOS на отдельных fixtures, но source Gram sham часто равен. 11213 source-compatible 18/18 против nearest17/18 и baseline12/18, corrected11239 source12/18 против nearest12/18 и baseline9/18. Два codebook-covered owners 30/36 против 29/36 ближайшего поиска. 11239 исходный negative был confounded целым отсутствующим lexical class: найден и исправлен source-only Latin split, исторические raw сохранены. [Wave18I](blue_wave18_ca3_source_gate/BALANCED_11239_REPORT_RU.md).
- 11273 полное удаление общего ONSET повысило detached contrast 5.86x, но native2/18, 16 no_mesh_event против stock10/18, scalar6/18 и random9/18. 11279 partial 4 arms одинаково6/18, все18 EOS. Не продвигать. [Full](blue_wave17_phase_isolation/centered11273/REPORT_RU.md) / [Partial](blue_wave17_phase_isolation/partial11279/REPORT_RU.md).
- Wave19 native seed11303: предварительно наблюдались 48/54 baseline и 54/54 source-compatible, 48 receipts unchanged. Raw финальный журнал утрачен при прерывании, controls и независимая репликация не подтверждены. Не считаем полноценным научным результатом; не добавляем к 33 416 тактам.
- Никакой universal native learning/continual retention или полного раскрытия архитектуры пока не доказано. Истинная задача: разделить acquisition M, native W/Θ и free expression. Three-direction hard class source control обязателен перед дальнейшей оценкой Wave19. Native growth/continual A→B/B→A подготовлены, не проведены.

## Рекомендация

В общий review первым вынести узкую one-view оптимизацию с CAS/паритетом и opt-in junction для шумных перекрывающихся данных. Сохранить резервную геометрию как наиболее перспективный новый архитектурный кандидат, проверить отличие от full dense/nearest и hard-class на двух fresh CPU owners, затем ограниченный GPU smoke только при квалификации. Не сливать весь исследовательский архив как единицу интеграции. Ask to Test #22: 91 комментарий, новый запрос не выявлен на финальной сверке. 
