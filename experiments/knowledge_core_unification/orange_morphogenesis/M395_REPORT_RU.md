# M395 — нативный перенос предсказанной геометрии, строгие контрольные поля

Три независимых малых Flat (2×128) в не qualified M263 runtime candidate (source 233-file SHA 87de8c34...6c71, candidate 235-file SHA f0102d09...3eb1e, torch 2.14.1+cpu). Реальные source-held HAPT, 7 удержанных участников × 3 заранее выбранных consecutive split seeds. Один action query и фиксированная целевая action для каждого seed. BPE cue, Theta, RNG и стартовая физика одинаковы. Privileged teacher — поле actual held target sign vector, используется исключительно для offline проверки. Нормированные 256D поля: true source-conditioned forecast; same dose prior; wrong-observer counterfactual (действительное измерение другого участника, корректное для его собственного источника); same packet simple nearest; coordinate-shuffled equal norm. Никакая внешняя логика не выбирает спайки/ответы.

| Field | средний cosine к teacher field | branch MSE | spike MSE | MESH MSE |
|---|---:|---:|---:|---:|
| Current context | .83623 | .07618 | .0001395 | .00001351 |
| Population prior | .83225 | .07773 | .0002790 | .00002702 |
| Other observer | .83336 | .07717 | .0002790 | .00002702 |
| Nearest | .77877 | .11072 | .0002093 | .00002026 |
| Permuted | -.02334 | .60044 | .0087426 | .00225468 |

21/21 exact current field replay, 2604 physical test ticks+192 warm. Context branch ближе в 13/21 против prior, 12/21 other observer, 15/21 nearest, 21/21 permuted. Spike ближе лишь 3/21 против prior/other observer, совпадает с teacher 19/21. Dose max относительная разница против teacher 4.77e-7 current/other и 2.38e-7 prior/nearest, permuted до 1.47% downstream difference, input norm равна 1. Никаких измерений энергии и free speech.

Важный отрицательный результат: контекст имеет очень малое численное преимущество (~2% branch MSE), но **не доказывает превосходство над сильным равным по источнику контролем**, и spike output почти не различается. Большая пропасть со случайной перестановкой не равна семантическому результату. Сохраняем как исследовательскую диагностику, не включаем default.
