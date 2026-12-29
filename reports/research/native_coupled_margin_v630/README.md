# V630 — совместный допустимый шаг по старым margins
**Статус:** математический guard, native scoped adapter и экспериментальный runner добавлены; 10 целевых тестов (synthetic/math, не native benchmark) прошли. Native пилот 6273 запущен; его результаты ещё не квалифицированы. Не изменены main, нативное ядро или default runtime.

## Механизм
Для текущих old trace scores (s_{ic}=x_i^T w_c), (y_i) — реальная обучающая target column.
Фиксируются нижние границы (f_i^C = \min(s_{iy}-\max_{c\ne y,EOS}s_{ic},0.1)) и (f_i^R = \min(s_{iy}-s_{i,EOS},0.1)) для CONTINUE, (f_i^R=\min(s_{i,EOS}-\max_{c\ne EOS}s_{ic},0.1)) для STOP.
Нижняя граница неправильного исходного margin не выдаётся за приобретённый навык.

Для совместного набора явных proposal vectors (\delta_c) и одной общей шкалы (a\in[0,1]):
(m_{i,c}^{new}=m_{i,c}+a x_i^T(\delta_{y_i}-\delta_c)\ge f_i).
На каждый отрицательный slope точная граница (a\le (m-f)/(-slope)). Все изменяемые конкуренты проверяются отдельно; среди неизменяемых slope совпадает и их максимальный score точно определяет наиболее строгого конкурента. Без top-k укрытия. Норма каждого столбца ограничена исходной сферой, положительный корень quadratic directional constraint; атомарная транзакция проверяет фактические округлённые float32 score и норму до записи. Неприемлемая шкала 0 — no-write, не синтетический event.

Существующий waterfill формирует локальный proposal target/rivals/EOS из фактически наблюдавшегося native credit. Контроль exact nullspace direction (d_0=(I-QQ^T)x); альтернатива (d_b\propto d_0+b QQ^T x), масштабирована до (||d_0||). Поэтому общий направленный коэффициентный gain и максимально возможное displacement при каждом кредитном входе сопоставимы; это не равенство траекторий после разных обновлений. Один и тот же восстановленный владелец, W, полные wide traces и посещения, до B4 выбор не зависит от heldout. После B4 защита захватывает также фактические dynamic A training traces; исходные floors проверяются отдельно. Контроль exact сохраняет все старые scores, альтернатива сохраняет margins, не утверждает битовую эквивалентность scores.

### Первичные источники
- Farajtabar et al., [Orthogonal Gradient Descent for Continual Learning](https://proceedings.mlr.press/v108/farajtabar20a.html), AISTATS 2020 — conceptual exact-output protection analogue, not reproduction.
- Lopez-Paz and Ranzato, [Gradient Episodic Memory](https://proceedings.neurips.cc/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html), NeurIPS 2017 — conceptual inequality memory protection analogue, not exact algorithm or biological equivalence.
- Предыдущий эксперимент [V629](../native_event_admission_v629/README.md).

### Тесты
10 passed: joint cancellation vs blocked single write, exact outside rival, STOP, sphere boundary, wrong initial margin, fail-closed invalid/foreign writes, rounded multirow full table, brute-force comparison, equal directional norm, local bounded proposal.
