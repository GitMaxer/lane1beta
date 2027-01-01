# A59 — source-current геометрия с локальными ревизиями и точной верификацией

SourceBandAtlas использует canonical lazy PhaseSource, frozen FIT key-only median tree, explicit global/local band allocation и точную FP32 geometry. Same-key value correction пересчитывает только собственную ячейку (плюс глобальный prefix если есть), не изменяя allocation. Новый/перемещённый/удалённый ключ требует полной canonical layout rebuild, invalidates старые lease/permit. Источники с уникальными идентичностями и witness; stale, conflicting, unknown, consumed, foreign и retired/reforged controls в контрактных тестах. One-shot post-rank candidate check, **не** score mask, прямой lookup, внешняя гарантия истинности или разрешение исполнения.

Три новых seed11801–3, 72 пары реально наблюдаемых альтернативных object witnesses одного S/V из HELD GUM/PUD после TRAIN/CAL exact tuple exclusion; по 15 других witnessed keys на synthetic bank. Не утверждаем, что эти альтернативные высказывания являются хронологическим изменением факта. 512D fixed total payload; full 50 257 candidates. Same-key replacement на всех 72/72 owners exact canonical rebuild. Global baseline A25 nested tree, local4 adaptive, hybrid2 adaptive с общей 64D полосой. Во всех чтениях wrong numerical candidate никогда не проходит source check; 3 local4 query до ревизии без финансируемой полосы отказаны, поэтому 69/69 реально выданных stale permits заблокированы; global/hybrid72/72.

|geometry|old/new correct|both correct /72|independent protected C coords|4 other queries per bank exact /288|correct retained /previous correct|mean read width|
|---|---:|---:|---:|---:|---:|---:|
|global|67/63|58|0|0|258/262|512.0|
|local4|63/67|61|26496|220|265/267|160.5|
|hybrid2|67/67|62|14976|0|263/271|302.6|

Local4 выделяется exact protected geometry, qualified content retention и узким чтением; shared global prefix hybrid2 меняется даже для независимых charts, поэтому 0/288 exact full query (хотя локальный chunk сохраняется). Ни один вариант не имеет 72/72 correct both. Не активировать механически: при смене key/layout необходимы stale lease, source verification и повторная квалификация. 2 новых contract tests pass. No native runtime change.
