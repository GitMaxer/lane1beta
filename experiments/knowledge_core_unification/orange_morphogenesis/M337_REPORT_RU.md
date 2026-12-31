# M337 — квалификация всех вложенных смысловых свидетельств

На этапе проверки `LexicalHierarchyReceipt` агрегированное field и lexical receipt были exact, но вложенный `hierarchy` tuple ещё не сверялся отдельно; это могло разрешить поддельное metadata при неизменном поле. Теперь verify сравнивает каждое source-current inner receipt в том же порядке observed sense set: root, width, mode, owner pin, one-hop policy, source path evidence, unresolved, numeric bytes/pin и inferred/execution flags. Никаких изменений legitimate field computation.

Регрессии: пустой/переставленный hierarchy tuple, удалённое inner evidence, поддельный inner execution flag — 4/4 refused при том же aggregate field; ранее проверенные valid/partial/stale/revoked cases pass. 2 focused tests. Это исправление research owner integrity, не изменение native runtime.
