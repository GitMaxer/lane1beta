# Сверка Purple с Wave15B

Вторая синхронизация часа: 628fcd3629fce8ec6c88250eb436b047b6cee8fd
на основе Wave15A. Все 79 новых/изменённых путей Wave15B приняты
вербатим; нет конфликтующих файлов. Все Purple P101–P110 сохранены.
Main/native/training не изменены.

Wave15B вводит source-role/scoped geometry на actual Flat input,
отдельные ScopeKnowledge/OrientationBank, копирование-on-write HKB,
скалярные геометрические сертификаты и affine capacity.
Это высокоприоритетные upstream реализации; P108/P109/P110 — независимые
детачед тесты scope (точные BPE inputs без Flat), а не предложение
заменить upstream. Не сводить 64D локальную геометрию к полному M.
Свежая P106 адаптация использует существующий Wave15B
ExperienceCore._read_memory вместо построения второй полной M,
поэтому сохраняет его copy-on-write и tracked revision path.
В тесте 24 records / 256D неизменённая защищённая страница reused
по object identity, старый owner остаётся отдельной валидной
генерацией, exact branch results и Θ прежние.

P107 compact factor screen не заявляется предпочтительным
скалярному сертификату Wave15B. Последний требует значительно
меньше derived cache; перед выбором нужен matched benchmark.
P109 independent scope partition показывает, что добавление
новых correlated markers может разрушить старое прямое unbinding
(136/144 отказов), а совместный solve и adaptive pages сохраняют
scope candidates; это мотивация для дальнейших source-qualification
тестов, не native activation.
