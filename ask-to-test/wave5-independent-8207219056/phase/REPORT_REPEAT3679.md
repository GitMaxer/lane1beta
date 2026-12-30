# Ask to Test — независимый Wave5 phase+slack, fresh source-disjoint seed3679

**Положительный результат с действительно равной фактической дозой.** Phase+slack сохраняет A24/24 и приобретает 12/24 новых свободно выражаемых B-ответов; matched slack и angular/norm sham оба A21/24, B0/24. Строгий joint A24/B24 не достигнут. Один независимый seed, ограниченное поколение, никаких утверждений о default. Исходный seed3677 остаётся отдельным заранее квалифицированным отрицательным результатом A_NOT_QUALIFIED; не заменён новым seed.

## Воспроизводимость

Точное нативное Wave5 `222ecf8da2bfefef2aa0f13bc231c1d1cec9347c`; 50257 токенов, CPU 4×256, фиксированный seed3679, Martin/Andrew/Samuel/Vincent → cyan/ivory/navy/plum, 51 уникальный фактический source/BPE и literal span. По сравнению с исходным seed3677 пересечение обоих наборов raw SHA и BPE последовательностей равно нулю. Пререгистрация допускает обычное A96→A192→A288 с неизменными A24 панелями; A24 уже 24/24 на первой A96 при A0/24 исходно. Не потребовалось дополнительных уроков или отбора образцов. Обучение использует native spiking/dendritic/hippocampus и тот же Blue witnessed-role mechanism во всех arms; это не самостоятельное распознавание ролей без внешней разметки.

A96: 960 физических тактов, 192 writer receipts, 183 scored, actual W path 49.07365616969764. Контрольная B96 calibration на том же приобретённом owner: ONSET31.307822734117508, STOP8.356776194646955; fixed 65% target: ONSET20.35008477717638 + STOP5.431904526520521 = **25.781989303696903**. Не используется heldout fit.

## Доза и нативный outcome

| Arm | ONSET actual W path | STOP actual W path | TOTAL actual W path | A exact (held) | B exact (held) |
|---|---:|---:|---:|---:|---:|
| slack matched | 20.350082787248 | 5.431902528536 | 25.781985315784 | 21/24 (7/8) | 0/24 (0/8) |
| phase+slack matched | 20.350082776628 | 5.431902525539 | 25.781985302167 | 24/24 (8/8) | 12/24 (4/8) |
| sparse angular/norm sham + slack | 20.350082778651 | 5.431902537930 | 25.781985316581 | 21/24 (7/8) | 0/24 (0/8) |

Фактическая величина суммарного представленного W path измерена нативным writer после округления FP32 на каждой позиции. Независимая сверка writer receipts, before/after W lineage, 192 позиций на arm и обоих фазовых totals прошла. Размах фактического total между всеми режимами **1.4413817695e-8**, underfill каждой фазы приблизительно 2e-6; все individual и pairwise gates успешно пройдены. Это не просто потолок norm или величина requested gradient. Sham сохраняет угол и norm отклонения относительно фактического нативного вектора ошибки на собственной ONSET траектории, но направляет тангенциальный компонент на четыре SHA-фиксированных distractor column вне teacher/EOS. Максимальная погрешность локального matched cosine 7.16e-9, относительная погрешность norm 2.93e-8.

Roundoff и временное распределение нельзя считать полностью одинаковыми. Фактические дозы по трем B waves:
- slack: 15.05988419 / 10.72210113 / 0.0;
- phase: 16.02323543 / 9.75874986 / 1.36e-8;
- sham: 15.15787663 / 10.62410869 / 0.0.

Реальные ONSET/STOP eventful slots: calibration91/72 (все scored W nonzero), slack91/69, phase90/75, sham94/83; у каждой calibration/arm ровно 96 ONSET и 96 STOP. Calibration actual total 39.66459892876446, распределение по волнам 15.0598841868 / 13.5249753799 / 11.0797393620. Значимых W writes >1e-6: 57/43, 58/37, 57/46. Физические события не навязывались; одинаковые total не делают одинаковыми число событий, temporal path, physiology или energy. Итоговый W displacement L2: slack8.55428, phase7.91622, sham8.49171; изменение в защищённом A span: 6.45087, 5.01118, 6.50461 соответственно.

## Что реально выучено

- Все **24/24** native B first-step observations были eventful во всех режимах, т.е. нулевая точность контроля здесь не объясняется отсутствием first event. Slack и sham дали immediate learned EOS на всех 24 B. На A оба контроля потеряли те же 3 конкретных ранее приобретённых ответа Vincent, перейдя к немедленному EOS. Phase все 24 прежних ответа сохранил.
- Phase выучил **ровно две из четырёх** новых конкретных ассоциаций: Samuel→navy и Vincent→plum (по 6/6 с правильным первым токеном и естественным EOS; по 2 held на класс). Для cyan/ivory (12 случаев) phase выводит прежние имена **Samuel/Vincent** (6 каждый), а не cyan/ivory. Значит эффект не глобальное полное усвоение B: сохранённое A продолжает конкурировать с новым знанием на двух B-классах. 
- Native teacher-correct-prefix STOP диагностика на 8 A-held: 5/8 slack, 8/8 phase, 6/8 sham; остальные недоступны. Это дополнительный тест, не подмена free exact.
- Ни одной ложной authority в отрицательных источниках (3 на arm). Все native owner/RNG/clock, bank, sidecar и W-related state после каждой траектории восстановлены без изменений. 4×960 B train ticks плюс 960 A = 4800, 209 native free panels/1587 физических eval ticks, отдельные 24 teacher-prefix diagnostics. Wall 2246.43s, peak RSS 1,255,140 KiB. Никаких GPU claims.

**Научная интерпретация:** в этом независимом приобретённом owner направление фазового teacher contrast даёт причинный прирост свободного обучения и удержания против двух controls при фактически одинаковом суммарном и per-phase бюджете W path. Это поддерживает инженерную ценность Blue06/07 phase+slack и впервые отвечает на matched dose/sham objection для данного seed. Не решено приобретение всех четырёх новых классов, прочие временные/физиологические механизмы различаются. Для general qualification нужно независимое повторение и дальнейшая локализация интерференции оставшихся двух классов, а не повышение дозы задним числом. В текущем виде не default, не merge в main.

## Receipts
- Публично переносимый raw представлен двумя gzip shards ≤40 MiB в `run3679/raw_parts/`; полная обратная сборка raw верифицирована, см. RAW_REASSEMBLY3679.md.
- `run3679/fresh3679.jsonl`, 7151 строк, SHA-256 `43b4d43c74a2df2d660f2c11b86fbe6af19dc93c3f83b7c1b44ccd8db36c010e`.
- `run3679/audit-final.json`, SHA-256 `62b599c43e1828de481b2fd7d68e3fe636dad29b6e14b353a613473e452d9bb0`.
- Дополнительная сводка `repeat3679_summary.py` / `run3679/summary-final.json`.
- Стартовая пререгистрация и frozen source manifest в PREREGISTRATION_REPEAT3679.md, REPEAT3679_SHA256SUMS. Original seed3677 raw, abort and localization preserved separately. No changes to Blue/main.
