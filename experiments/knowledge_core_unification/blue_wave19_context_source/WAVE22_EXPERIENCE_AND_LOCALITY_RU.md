# Wave22D — новый независимый опыт, точная локальность и безопасный бюджет

## Добавление, а не только ревизия имеющегося факта

Предыдущий immutable ledger умышленно принимал неизменный roster FIT/TUNE/GUARD. Новый отдельный `wave22_experience_growth.py` допускает только фактически засвидетельствованные независимые новые FIT entities/groups или фактически отозванные группы, при фиксированной Θ. Старые retained observations, TUNE и GUARD неизменны; новый roster не имеет права скрывать ещё живую группу. Источник canonical HKB, preallocated anchors не содержат факта до поступления внешних co-witness packets.

Три новых seed 11701/11707/11711, consistent и conflicting additions на каждом. На каждую из шести моделей 12 независимых новых entities, 24 actual source packets; всего 72 новых независимых события и 144 packets. Полные счётчики по фиксированной Θ совпадают с прямым пересчётом, typed-flat conditional совпадает с posterior (6/6). При противоречии ранее почти детерминированная вероятность снижается примерно до .54–.61; старое свидетельство не стирается. M2 отзывает именно шесть наборов новых групп, старый roster восстановлен при новом owner digest.

Первая legacy global conditional реализация сохранила только 18/26 незатронутых tuple posterior побитово на каждом запуске (математическая величина может оставаться той же). Локализовано: полная нормализация joint, затем условная нормализация создаёт лишний общий знаменатель; при добавлении наблюдения он меняется даже для непричастной клетки. `wave22_factor_local.py` использует **только raw local count slice + smoothing, затем одну нормализацию**, если separator выбранного ordered junction factor целиком задан наблюдаемым cue; предыдущие факторы сокращаются, последующие без наблюдений интегрируются в 1. Для произвольного overlapping graph или pooling не применять этот shortcut. Свежая реальная проверка 4 seed: **180/180** защищённых posterior byte-exact против **151/180** старого global пути; максимальное отклонение от прежней математической вероятности 2.22e−16. Это численная локальность, не доказательство семантического эффекта округления.

После исправления **156/156** непричастных клеток preserved, **162/162** исходных posterior восстановлены после отзыва, 30/30 stale/duplicate/unobserved/roster-omission refusals и replay идемпотентен. Guard: 1/3 consistent additions квалифицирован в изменённом контексте, 0/3 conflicting (неизменный независимый GUARD справедливо не разрешает автоматическое изменение убеждения при противоречии). Прирост знания M при фиксированной Θ — на уровне наблюдённых фактов и posterior; **это не нативный skill acquisition**. Реальная нативная проверка текущей M-ревизии сохранена отдельно. Не активировать в main.

## Межконтекстный мост: чистый контроль после выявления отсутствующего класса

Исходный fixed diagonal split случайно исключал весь anchor class при x−y. Исправлен независимый источник-only Latin transversal, сбалансированный по anchor FIT posterior без target-context/HELD labels. Все три строки оператора имеют реальную FIT поддержку. 18 реальных source panels, шесть seed × deterministic/mixed/random, 280 независимых отсутствующих локальных FIT tuple observations на каждый режим:
- deterministic: soft bridge, typed transition, typed permutation — все 280/280. Nearest local 0/280.
- mixed: soft182/280 и NLL .6596, typed transition182/280 и NLL .6605, rigid permutation183/280, но NLL 2.0761 и 0/6 guard admits. Soft and typed 6/6 CAL admits. Soft gain над typed практически отсутствует.
- random: soft and typed 0/6 CAL admits. Не выдавать за независимое приобретение закона.

Идентифицируемый межпространственный оператор полезен для заполнения отсутствующих клеток, но простая сильная типизированная реализация пока равна; не выдавать выученную биективность/п prior за наблюдение. Отрицательный исходный split сохранён.

## Hard budget: неопределённое разрешение не должно бесконечно расходовать compute

После независимого CAL route lock (Wave22C), hard budget ограничивает total scalar-products на batch. На shifted input prefix uncertainty может потребовать слишком много эскалаций; неясные случаи после исчерпания бюджета остаются явным отказом, а не случайным ответом. Четыре новых seed ×192 matched/shifted:
- matched 708/768 против fixed full676/768, 0.589× scalar-products, 0 refusals.
- moderate shifted 594/768 против578/768, 0.874×, 0 refusals.
- severe shifted: 30/768 против full23/768, 146 явных отказов, 0.9994× budget вместо 1.1895× без cap. Остальные ошибочные candidate guesses не становятся фактами. Отдельные receipts `wave22_resonator_severe_receipts.json.xz`. Не претендует на distribution-free гарантию при сдвиге. Номинальный confidence порог калибруется до HELD; fixed full не получает больше каналов информации. Detached, без нативных тактов.

## Class-aware credit (native)

Новые 11379/11383, три arms (stock, foreign-common residual, same-angle same-own-prototype sham), одинаковое число уроков, target используется только в обычном teacher-credit, не на свободном чтении. Candidate подавляет компонент чужих class prototypes ортогонально своему; проверяет неизменную норму и невредящее собственному prototype направление на локальном W update, STOP unchanged. Нативный free-read/old/EOS guard оба раза **отказал** до HELD; 5% W dose cap пройден. 11379 HELD 11/16 stock, 7/16 candidate, 9/16 sham; 11383 HELD1/16 stock, 7/16 candidate, 0/16 sham, но есть старые потери и EOS regressions, поэтому held-only улучшение не является безопасной активацией. 10 936 factual CPU ticks. На шести независимых owners ни один из проверенных .75 residual-class/retention guards не прошёл; не включать их без новой причинной модели, не делать вывод универсального улучшения.

## Воспроизведение

`audit_wave22_experience_growth.py`, `audit_wave22_factor_local.py`, `wave22_bridge_balanced.py`, `wave22_resonator_hard_budget.py`, `wave22_guard_discriminative.py`. Source/freeze receipts и все отрицательные случаи рядом; unit tests 17/17. Только Blue. Native runtime не изменён.

## Probabilistic locality — отрицательная сверка

15 реальных panels на пяти seeds; предыдущая гипотеза о потере unaffected context из-за повторного guard оказалась неточной. Для seed11417 недоступная область уже была unqualified в M0; её нельзя считать утраченным ранее освоенным carrier. `wave22_probabilistic_locality.py` допускает наследование только при полном совпадении FIT/CAL/GUARD raw records и всех 9 posterior; unchanged current contexts наследованы 27 раз. Exact 240/240 ранее доступных непричастных carriers и 135/135 changed guard decisions unchanged; 30 неподдержанных в M0 не объявляются восстановленными. Фактического прироста против fresh lease в этих 15 panels нет. Не активировать наследование как лечение отсутствовавшего дефекта. 
