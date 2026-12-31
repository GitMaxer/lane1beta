# P135 — раздельный кредит content/EOS, matched physical time

P132 native stock mini-acquisition давал 50 premature
learned EOS и 6 eventless из56, 0 полных ответов.
P135 изменяет только обучающий task_modulation штатного
native SLL.learn (process-local исследовательский wrapper,
тот же physical prediction-credit, не новый score writer).
Stock1, content1/EOS.25, uniform.625 — matched nominal
масштаб при одинаковом числе двух target positions.
При inference EOS разрешён всегда, full vocab 50 257.
Два controlled seed10481/10487, 6 arms, stock replays
совпали со всеми исходными P132 полями точно.

128 training ticks на каждом arm, 32 content +32 EOS
calls, соответственно одинаковое время представления.
Actual learning eventlessness различается.
Evaluation ticks stock196+196, EOS25 201+218,
uniform196+196, всего **1 971 physical ticks** (768 train,
1 203 eval). Отдельно actual credit receipts.

| По двум seed | Stock | EOS.25 | Uniform.625 |
|---|---:|---:|---:|
| Old before full | 0/8 | 0/8 | 0/8 |
| New train full | 0/16 | 1/16 | 0/16 |
| New held full | 0/16 | 0/16 | 0/16 |
| New train/held teacher onset top1 | 0/32 | 5/32 | 0/32 |
| Content actual updates | 37 | 37 | 36 |
| EOS actual updates | 40 | 36 | 40 |
| EOS applied readout delta norm sum | 13.09 | 2.94 | 8.19 |
| Content applied readout delta norm sum | 12.13 | 12.14 | 7.38 |

**NO-GO all 0/6.** EOS.25 действительно убирает
premature stopping на части источников, но не
устраняет механизм выбора содержания.
- seed10481: новый train 1/8, held0/8; большинство
  новых источников eventless вместо premature EOS.
- seed10487: все новые свободные outputs содержат
  один и тот же повторяющийся token до бюджета, EOS
  после content не выбран. Teacher content target
  иногда rank1, но другой класс выигрывает на большинстве.
  Нельзя считать это learned termination или успехом.
- Uniform matched nominal scale не даёт нового ответа,
  следовательно простое общее уменьшение learning
  gain не объясняет изменение EOS. Realized update
  sums отличаются: не притворяемся exact norm match.

Следующий шаг — диагностировать, отделены ли физические
onset/termination features и условные content classes
до W. Не маскировать EOS при inference и не выбирать
постфактум другую .25. Нужна фазово-условная локальная
пластичность/адресация только после измерения
первых физических потерь. Runtime/default не менялись.
