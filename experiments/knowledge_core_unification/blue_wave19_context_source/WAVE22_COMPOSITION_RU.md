# Wave22F — две независимые связи и свободное двухтокенное выражение

Две тройки отношений найдены по фактическому HKB FIT. Запрос содержит четыре видимых типизированных фактора и контекст; оба скрытых значения принадлежат разным связям. Source-only lexical compiler учится по observed forms. Шесть из девяти классов совместных ответов обучены; три whole joint classes **никогда** не встречались в native training (при этом отдельные токены всех ролей встречались). Новые wording и unseen cue combinations отдельно. Independent HELD covariate support использован только для выбора доступных тестовых input tuples; labels не использовались для выбора. Учитель выводится из M0 source posterior, независимые held observations проверяют ожидаемую пару. M1 меняет одну связь в одном контексте, другая связь source posterior exact. При source preparation обнаружено и исправлено микроскопическое нарушение bit-locality global normalization (см. Wave22D), а также слишком строгий первоначальный isolated-factor gate, не учитывавший observed separator. Это не нативный эффект округления.

Полный словарь, actual free generation, два content tokens и EOS. Оба fresh geometry владельца приобрели лишь часть тренировочных комбинаций:

| seed | train exact/18 | newform/18 | newjoint/18 | newpair/20 | overall | EOS |
|---|---:|---:|---:|---:|---:|---:|
|11543|8|4|1|1|14/74|57/74|
|11549|12|8|0|4|24/74|74/74|

Gate baseline (12/18 train +6/18 newjoint) отказал обоим; не потрачены такты на бесполезную M1 expression. Источник НИКОГДА не подставлял два целевых токена в свободное чтение. Нативная composition не квалифицирована (1/36 newjoint). Полноценный typed joint class control обучается отдельно с тем же schedule, без нужды объявлять geometry superiority заранее.

## Причинная локализация

На обоих geometry owners: первый raw query имеет 40 unique SHA из 74, а **actual presented CA3 input после геометрического binding — 74/74 distinct**, затем фактический первый selected physical pole — только **18** уникальных. Все **36/36** withheld-joint surfaces переиспользовали существующую train physical row на первом cleanup. Ordered cleanup signatures при всей генерации содержат 55/74 уникальных; 9/18 на seed переиспользуют полный ordered train signature, остальные later trajectory отличны, но не дают строгого нового ответа. Не сводить проблему только к блоку генерации EOS: 11549 EOS74/74, joint content0/18. Источник различает два фактора, CA3 выбирает единый исторический навык до их выражения. Отдельная detached coverage в историческом source-typed bank: для каждого нового joint cue есть ранее освоенная строка, соответствующая каждому из двух факторов отдельно, но нет строки искомой совместной пары. Следующая рабочая гипотеза — **source-qualified ordered composition of acquired physical roles**, вместо единственного nearest historical row; не подставлять целевой токен или teacher STOP/position при свободном чтении. Только будущий native контроль может квалифицировать эту гипотезу.

Воспроизводимые compact receipts, per-position free first/second, natural EOS, raw/presented/selected signatures: `wave22_joint_composition.py`, `analyze_wave22_composition.py`, `analyze_wave22_composition_transport.py`. Main не изменён.

## Оба сильных typed controls завершены

| seed | typed train/18 | newform/18 | newjoint/18 | newpair/20 | overall | EOS |
|---|---:|---:|---:|---:|---:|---:|
|11543|8|4|0|0|12/74|57/74|
|11549|3|3|0|0|6/74|45/74|

Одинаковые lessons, 1 512 train physical ticks на каждом arm; свободные tick counts различаются из-за length/termination. Geometry overall38/148 против typed18/148; EOS131/148 против102/148; **новые joint classes всего1/36 против0/36**, оба baseline gates ложны. Typed first CA3 presented61 и58 distinct vs geometry74/74, однако actual selected снова18 rows и все held novel1st cleanup повторяют train row. Поэтому geometry лучше выражает часть освоенных сочетаний, но пока не решает native multi-factor composition. Четыре actual completed owners: 9 907 ticks. 
