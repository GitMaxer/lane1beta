# P139 — новый синоним не должен наследовать все чужие смыслы

У P124 условный смысл определяется доменом. Но если
новый raw surface записать глобальным alias к старому
лексическому адресу, он унаследует **другие** значения
полисемичного слова без свидетельств. Например, на
авторском корпусе phoned → called только в contact,
не автоматически called в naming. Это важная граница
между lexical equivalence и смысловой идентичностью.

Новый AliasMemory: две независимые пары наблюдаемых
исходных clauses подтверждают (surface, domain) →
canonical lexeme. Surface anchor учится отдельно.
Alias только выбирает существующий qualified base
sense адрес; без прямого base support отказ, ни одной
транзитивной цепочки. Не может переопределить прямой
противоречащий sense. Конфликт/отзыв локален, source/group
не переиспользуются в других lanes; scope независимо
проверяется, нет факт-авторизации.

2 свежих Flat CPU seed10523/10529 ×256/512D, 8 новых
surface aliases, два направления роли, три scopes,
6 новых пар имён, 0 физических тиков.

| 4 panels | Результат |
|---|---:|
| Известный surface до alias pair witnesses | 1152/1152 unknown |
| Alias после независимого domain evidence | **1152/1152 correct** |
| Strong exact factor | 1152/1152 parity |
| Cross-domain неправильное наследование у глобального alias baseline | **1152/1152 false accepts** |
| Scoped alias cross-domain | **1152/1152 refused** |
| Foreign source / scope | 1152/1152 отказ каждый |
| Multi-context с неподтверждённым доменом | 24/24 отказ |
| Local alias conflict / другие protected | 4/4 /28/28 |
| Отзыв конфликта восстановил | 32/32 |

1/1 unit test (domain isolation, conflict/revoke, chain
refusal). Все4/4 gates; underlying numerical sense M
не менялась. Глобальный alias comparator намеренно
воспроизводит небезопасную гипотезу, не заявляем, что
он был активен в stock. Авторский маленький lexical
panel, не общее изучение синонимов без независимого
источника. P140 связывает с тем же общим HKB адресом
через P137 compact coordinate. Никаких runtime изменений.
