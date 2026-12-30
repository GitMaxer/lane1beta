# G12R — источник потерянного старого read и адаптивный read-space bridge

**Два уровня доказательств:** 108 пар реальных нативных наблюдений A до/после B трёх *завершённых* ветвей G12c; отдельная вычислительная (detached) кандидатная геометрия без запуска организма. Seed3577 уже наблюдавшийся. Исходный G12c в целом прерван, sham не завершён; здесь не достраиваем его. Нет нового обновления W, нового native обучение, свободного вывода, GPU или подтверждённого retention. В отчёте реальные физические записи отделены от гипотетического нового read.

## Физическая причинная локализация: стабильный CA3, меняющаяся динамика

В true conflict-only из G12c ровно 96 B записей и **0 из них в старую A строку**. Все36 старых A источников сохранили выбранный q и индекс реального CA3 row до/после (в том числе незнакомые A источники); у всех36 поменялись байты первого 516D read, полного score и W хеш. Для8 действительно выученных старых A ответы потеряны. Из архивных кадров:

| Медиана/точное совпадение среди 36 actual paired A | stock | precleanup | conflict true |
|---|---:|---:|---:|
| q+row полностью совпало | 36 / 36 | 28 / 36 | **36 / 36** |
| первый физический prefill input совпал | 36 | 28 | **36** |
| первый активный маршрут / полная последовательность совпала | 0 / 0 | 0 / 0 | **0 / 0** |
| prefill router-vector cosine | .9564 | .9554 | .9593 |
| prefill first Mesh cosine | .4281 | .7442 | .8007 |
| prefill sum(abs(spikes)) proxy, до→после | 218→158 | 218→274 | 218→153 |
| first decoder input совпал | 0 | 0 | **0** |
| first decoder input cosine | .6665 | .6998 | .7056 |
| first decoder router cosine | .6928 | .7207 | .7463 |
| first decoder active route совпал | 0 | 0 | **0** |
| first decoder first Mesh cosine | .7996 | .8542 | .7923 |
| число actual decoder frames до→после | 3→3 | 3→3 | **3→6** |
| decoder sum(abs(spikes)) proxy до→после | 79→6 | 79→60 | **79→5** |

Здесь маршрут есть наблюдаемые выбранные зоны, router-vector и веса участия; spike proxy — действительное арифметическое `sum(abs(spikes))`, не измеренная энергия и не афферентный ток. При одинаковом первом входе CA3 prefill меняется уже его роутинг/физическое состояние. Затем native decoder получает другой вход. В исходнике `Flat._language_token_components` формирует этот вход из syntax/readout/episodic/TDR/CA3 источников; текущие receipts не позволяют раздельно установить, какая составляющая вызвала смену. W hash изменился, но полной матрицы W не архивировали, поэтому невозможно честно вычислить отдельно causal score drift из изменения W и read. Не восстанавливаем из выходных score отсутствующие веса.

Фактические блоки обычного `CoincidenceLanguageLoop._event_code`, 516D:

| Блок | native структура | median cosine true branch all36 | TRAIN16 |
|---|---|---:|---:|
| 0:64 | event-sampled afferent `u` | .7206 | .7239 |
| 64:128 | history, onset близок к `u` | .7206 | .7239 |
| 128:384 | nonnegative binding, реальный learned E | .6589 | .6687 |
| 384:512 | population projection | .9889 | .9888 |
| 512:516 | rate profile | .6929 | .6929 |
| whole516 | весь реальный read до native SLL | .7748 | .7760 |

Основной геометрический сдвиг u/history/binding, population direction относительно сохранён. Rate signal меняется, но его амплитуда мала; сохранить его фактическую величину как свидетельство физиологии. Это сильнее, чем гипотеза «всё из-за CA3»; не автоматически доказанная причина определённого внутреннего нейрона или W.

## Отделённый кандидат адаптивного выравнивания read

`g12_read_bridge.py` принимает только наблюдаемые bytes source, owner, physical selected row, реальный native64 q, actual516 onset read и eventful. Обучаем остаток в двух блоках (`u`/согласованный history и binding), по реально сохранённой паре прежний/текущий *TRAIN template0*, не норме/значению ответа. Binding неотрицателен; для u и history одна согласованная геодезическая деформация; обе сохраняют норму (cap .25rad, gain .5). Population128 и rate4 байты оставлены точными. Owner/source/q/row проверяется, старый источник без квалификации, чужой owner, eventless, unknown или новая relation/facet — точный stock. Используем факт, что старый read действительно наблюдался, а не значение правильной роли или целевого токена для декодирования. Это **не нативное вычисление нового binding из E**. Математическая read proposal должна быть проверена в живом SLL отдельно с реальным механизмом credit, а не подменять внутреннее состояние молча.

Пререгистрация до held: `G12R_PREREGISTRATION_RU.md` + `SHA256SUMS_G12R_COMPONENT`; fit8 template0, CAL8 template1; каждая CAL должна улучшить нормированную полную chord distance ≥.02 относительно исходного и обоих exact per-block norm+angle controls; sham — независимая seeded signed tangent / positive binding permutation; deranged — другой disjoint-ref source остаток при том же role/facet. Все восемь literal chart CAL проходят, но это **четыре уникальных физических CAL состояния**, не восемь независимых: четыре разные q+row/read пары отличны от четырёх fit физических пар. В каждой точной CAL кандидат превосходит обе matched геометрии, например .59355→.40114; sham .62097, deranged .45078. Не использованы W, score или target при обучении и выборе.

| Наблюдаемые старые held источники | stock chord | candidate | angle/norm sham | deranged same-angle residual |
|---|---:|---:|---:|---:|
| 8 known paraphrase, предложено 8 | .677813 | **.479530** | .692592 | .533845 |
| 8 new partner, предложено 0 | .677813 | .677813 | .677813 | .677813 |
| 4 unknown ref, предложено 0 | .663560 | .663560 | .663560 | .663560 |
| 36 B, предложено 0 | exact stock | exact stock | exact stock | exact stock |

**Критический independent alias audit:** все 8 raw held известной перефразировки физически совпадали с TRAIN прежде *и* после B: точные q, row и 516D read bytes. 5 уникальных пар, 7 raw held повторяют fit template0, 1 повторяет CAL template1. Ноль физически новых held состояний. Поэтому даже красивый gain на этих 8 — не held native geometric generalization, тем более не retention. В истинном испытании прочих source combinations кандидат честно отказывается. Source orientation коллизии (отдельные literal route, одинаковое actual q/read) всё ещё есть; восстановление не разбирает, кто является отправителем в скрытой семантике. Принципиальный результат: **ограниченная target-free read deformation может вернуть геометрию реальных знакомых и отличающихся CAL states ближе к прежнему read, превосходя два matched detached controls, без изменения наблюдаемой физиологии.** Пока не доказано её полезное воздействие на native W/выход при drift.

## Следующий эксперимент

Нужен новый перспективный same-owner actual read-only causal contrast после обучения A→B: исходный SLL score в обычной реальной свободной генерации, только verified old-source local read transport, matched same-angle/norm sham и deranged. Не трогать физическую историю, не менять W для этого острого сравнения, не допускать row/source без фактического witness. Отдельно проверять EOS и конкретный прежний приобретённый ответ. Чтобы избежать alias иллюзии, заранее обеспечить независимые held physical read/q состояния, не просто другие bytes шаблона, либо честно ограничить conclusion знакомыми состояниями. Не запускалось без выделенного native слота.

Воспроизводимость: CPU offline, шесть unit проверок, raw G12c actual prefix SHA `670d8c76a7a8d1452429b8dac782bb69e39bff0107de9ea2cd73687db697f4de`; `audit_g12_read_bridge.py` отдельными проходами фиксирует fit/CAL snapshot до held, raw и lossless packed replay JSON byte-identical; `audit_g12_read_alias.py` независимый точный alias аудит. Результаты `results/g12r_3577/`. Никаких изменений main или native runtime.
