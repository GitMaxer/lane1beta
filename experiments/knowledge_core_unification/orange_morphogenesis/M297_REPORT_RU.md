# M297 — проверка антисимметрической геометрии траектории

Три исходных измеренных состояния actual KIT из действующих HKB receipts, FIT-only PCA8 приращений, signed area `a_ij = p_i q_j − p_j q_i`. При равном текущем состоянии и суммарном перемещении перестановка p/q меняет знак площади; проверено точно на FIT. CAL выбирает ridge, неизвестное четвертое состояние только HELD audit. 6 независимых actor split, 652 held sequences. Сравнение той же ширины signed/absolute, raw ordered и unordered; средние по панелям:

| Признаки | MSE | MSE при перестановке приращений |
|---|---:|---:|
| Current only | .059469 | .059469 |
| Current + sum | .068026 | .068026 |
| Current + ordered increments | .077427 | .095196 |
| Current + sum + abs area | .071565 | .071565 |
| Current + sum + signed area | .069868 | .071303 |
| Persistence | .132499 | — |

Знаковая геометрия лучше абсолютной 5/6 (−2.37% в среднем), но текущий state-only выиграл все шесть у signed, ordered и суммарных вариантов. Доказана algebraic order sensitivity, не превосходство предиктора. Не внедрять как default; история требует контекстно обусловленного допуска или обучения в более сильном source trajectory model. [KIT](https://doi.org/10.1089/big.2016.0028).
