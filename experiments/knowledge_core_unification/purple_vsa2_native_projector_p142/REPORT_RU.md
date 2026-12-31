# P142 — существующий native RMSProp и защита представлений

P138 показал, что actual SLL516D features уже позволяют
различить held роли content/phase, но readout W не
усваивает conditional response. Проверили уже имеющиеся
режимы: native projector_optimizer=rmsprop (per-column
squared-gradient EMA), native SLL representation/router
и mesh synapse freeze (не все apical/cortical updates),
и сочетание. Тот же P132 corpus, controlled seeds10481/10487,
тот же physical trainer и learned EOS при inference,
full vocab. Никакой новый score или optimizer code.
Stock baseline P132 ранее точно реплицирован P135/P138.

| Full native acquisition, 2 seed | Stock SGD | RMSProp | SGD freeze | RMSProp freeze |
|---|---:|---:|---:|---:|
| Old before | 0/8 | 0/8 | 0/8 | 0/8 |
| New train | 0/16 | 0/16 | 0/16 | 2/16 |
| New held | 0/16 | 0/16 | 0/16 | 1/16 |
| New teacher content top1 /32 | 0 | 1 | 0 | 10 |

**0/6 gates**, ни один независимый old acquisition
не прошёл. В freeze arms реально нулевые
mesh/temporal encoder и mesh synapse applied deltas,
не только флаг. Native RMSProp с штатным lr=.1,
decay=.99, eps=.0001 дал неожиданно большой readout
step: сумма actual delta norm ~787/868 у RMSProp,
~782/779 у RMSProp+freeze vs ~13.4/11.8 у SGD freeze.
Колонки EOS ~50–56, остальные ~24–42; SGD freeze
EOS~4.7–5.7, контент~1–2. Не утверждаем, что нормы
сами являются причиной, но масштаб RMSProp существенно
меняет реальный механизм. Часть content top1
появляется только при RMSProp freeze, при этом на
seed10487 многие ответы eventless после первого
токена (обучение остановки не квалифицировано).

Native physical train 128×6=768 ticks,
evaluation 200+196+212+196+196+206=1 206,
всего **1 974 actual ticks**. Вывод: не менять
optimizer/default глобально. Следующий контролируемый
вариант — локальный **bounded RMSProp projector**
с тем же native per-column scaling, но величина
rank-one update ограничивается нормой исходного SGD
при каждом actual teacher event, независимо от label
и held результатов. Это проверит направление
адаптивного кредита без 60× увеличения шага.
Нет runtime или raw trained state публикации.
