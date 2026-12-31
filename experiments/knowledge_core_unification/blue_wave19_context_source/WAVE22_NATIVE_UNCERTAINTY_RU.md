# Wave22E — нативное выражение неопределённости: факты, гипотезы и навыки

Неопределённость имеет другой смысл, чем просто близость векторных классов. Смешанные независимые actual HKB co-witness observations; вероятностный source model обучен FIT, set calibration на независимых CAL, guard на отдельной группе, HELD empirical observation distribution задаёт оценку: max class frequency <0.80 означает unknown. Это конечный экспериментальный критерий, не универсальная семантическая истина. См. [Gibbs, Cherian, Candès](https://arxiv.org/abs/2305.12616) о различии marginal/conditional coverage. Источник полностью отделён от native teacher target; 'unknown' — обычный заученный токен с естественным EOS, не внешнее правило генерации.

На seed11501 probabilistic source guard отказал до нативного запуска; три последующие source-qualified owners 11503/11557/11561. M0: в одном контексте уже освоена неопределённость, M1 новые mixed observations в другом, M2 новые ревизии возвращают предыдущее распределение, фиксированная W, same-owner. Source 64D carrier сохраняет typed relation geometry и confidence coordinate; strong four-state typed control отдельно обучается на тех же lessons и source states. Полный vocab 50 257, никаких token masks.

| seed / arm | M0 exact | M1 exact | M2 exact | M0 unknown exact | M1 новые unknown exact |
|---|---:|---:|---:|---:|---:|
|11503 geometry|50/54|32/54|50/54|18/18|0/18|
|11503 typed|44/54|28/54|44/54|14/18|0/18|
|11557 geometry|46/54|28/54|46/54|12/14|0/18|
|11561 geometry|54/54|38/54|54/54|18/18|0/16|

На трёх geometry owners **48/50** известных unknown с природным EOS, но **0/52** новых unknown — изменение source M само по себе стерлось при физическом выборе знакомой строки. 108/108 непричастных actual receipts protected. M2 возвращает прежние receipts. Нельзя выдавать сохранённый set/calibration за приобретённое нативное знание.

## Причинная передача текущего source set в ранее освоенный нативный навык

`wave22_uncertainty_retrieval.py`: 24 исторических actual CA3 rows, 6 каждого source-state; repeated exact TRAIN witnesses, source pin, exact current physical pole. Source-state — singleton class 0,1,2 либо genuinely multiple-element calibrated set (state 3). Никаких answer ID, EOS или evaluator target в selector. При изменившемся source set и несовместимой фактически выбранной CA3 строке разрешается поиск среди исторических навыков текущего source type. Same-M1 raw nearest и wrong-state controls. Факты и выводы сохраняют разные source authorities.

Новый фактический repeat 11503 и тот же frozen native owner внутри arms. M0 50/54; M1 без вмешательства 32/54, все 54 physical receipts **точно прежние**, даже для изменившихся наблюдений. Это локализация проблемы transport/CA3, не недостаток обученного словаря. Qualified 48/54, **16/18** новых unknown против 0/18 обычного M1, nearest1/18 и wrong-state1/18. Две поверхности неверны уже по независимому source criterion (один tuple: source singleton несмотря на empirical uncertainty); qualified решает 16/16 source-consistent unknown surfaces. Все 36/36 непричастных прошли побитово, прежний 32/36 exact сохраняется; EOS 52/54 unchanged. В qualified arm изменены 18 фактических selected rows. Это причинное использование обновлённого M для выражения ранее освоенной неопределённости, **не** новое физическое приобретение, не доказательство превосходства над простым типизированным set-state индексом. На этом этапе один квалифицированный repair owner; независимая проверка на 11561 запущена с требованием точного совпадения воспроизведённого full trained owner SHA перед повторным использованием ранее полученных baseline receipts. Результат должен учитываться только если этот guard пройдет и actual run завершится.

Воспроизведение: `wave22_native_uncertainty.py`, `wave22_uncertainty_repair.py` и `analyze_wave22_uncertainty.py`. Source-held distributions и compact full-vocab native receipts compressed XZ. Production/main не изменены.

## Завершенные typed контроли на fresh seeds

11557 typed M0/M1/M2 14/10/14, EOS46/46/46, unknown M0 4/14, новые unknown0/18. 11561 typed M0/M1/M2 52/41/52, EOS54/54/54, known unknown18/18, новые unknown3/16. Geometry M0 150/162 vs typed110/162, known unknown48/50 vs36/50; geometry M1 98/162 vs typed79/162, **но новые unknown сами по себе geometry0/52 vs typed3/52**. Ни один носитель не даёт универсального transport. Все шесть arms восстанавливают M2, 216/216 непричастных M1 receipts exact. 11561 fast repair попытка воспроизвела обучение (1440 ticks), но полный prior-trained hash не совпал при новой инстанциации; строгий guard отказал переиспользованию archival receipts. Не засчитывать как независимую repair replication. Новый fresh owner test переснимает базовый M0/M1 внутри единственного владельца (без архивного заимствования).

Независимый 11561 fresh retry завершил 1440 train ticks; exact prior owner hash снова не совпал, поэтому использован собственный same-owner baseline, и полный free M0 baseline сохранён до остановки: 54/54, EOS54/54, 540 actual ticks; M1/repair не завершены. Остановлено без claim об улучшении repair на втором seed. Сохранены partial receipts и отрицательная strict-hash попытка.
