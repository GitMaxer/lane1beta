# V630 — совместный допустимый шаг по старым margins
**Статус:** первоначальный нативный paired-пилот на seed 6273 завершён, независимая проверка ещё нужна. Не изменены main, нативное ядро или default runtime. После прерывания первого запуска на границе turn (exact B4, 01:15 UTC) идентичный эксперимент повторён целиком с 01:16:42 до 01:30:13 UTC. Первый неполный запуск не считается завершённым и не смешан с результатами второго.

## Механизм
Для текущих old trace scores $s_{ic}=x_i^T w_c$, $y_i$ — реальная обучающая target column.
Фиксируются нижние границы для CONTINUE: `fC_i = min(s_iy - max_{c != y, EOS} s_ic, 0.1)` и `fR_i = min(s_iy - s_iEOS, 0.1)`; для STOP: `fR_i = min(s_iEOS - max_{c != EOS} s_ic, 0.1)`. Нижняя граница неправильного исходного margin не выдаётся за приобретённый навык.

Для совместного набора явных proposal vectors `delta_c` и одной общей шкалы `a in [0,1]`:

`m_new(i,c) = m(i,c) + a * x_i^T(delta_y - delta_c) >= f_i`.

На каждый отрицательный slope точная граница `a <= (m-f)/(-slope)`. Все изменяемые конкуренты проверяются отдельно; среди неизменяемых slope совпадает и их максимальный score точно определяет наиболее строгого конкурента. Без top-k укрытия. Норма каждого столбца ограничена исходной сферой, положительный корень quadratic directional constraint; атомарная транзакция проверяет фактические округлённые float32 score и норму до записи. Неприемлемая шкала 0 — no-write, не синтетический event.

Существующий waterfill формирует локальный proposal target/rivals/EOS из фактически наблюдавшегося native credit. Контроль exact nullspace direction `d0 = (I-QQ^T)x`; альтернатива `db = normalize(d0 + b QQ^T x) * ||d0||`. Поэтому общий направленный коэффициентный gain и максимально возможное displacement при каждом кредитном входе сопоставимы; это не равенство траекторий после разных обновлений. Один и тот же восстановленный владелец, W, полные wide traces и посещения, до B4 выбор не зависит от heldout. После B4 защита захватывает также фактические dynamic A training traces; исходные floors проверяются отдельно. Контроль exact сохраняет все старые scores, альтернатива сохраняет margins, не утверждает битовую эквивалентность scores.

### Первичные источники
- Farajtabar et al., [Orthogonal Gradient Descent for Continual Learning](https://proceedings.mlr.press/v108/farajtabar20a.html), AISTATS 2020 — conceptual exact-output protection analogue, not reproduction.
- Lopez-Paz and Ranzato, [Gradient Episodic Memory](https://proceedings.neurips.cc/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html), NeurIPS 2017 — conceptual inequality memory protection analogue, not exact algorithm or biological equivalence.
- Предыдущий эксперимент [V629](../native_event_admission_v629/README.md).

### Тесты
10 passed: joint cancellation vs blocked single write, exact outside rival, STOP, sphere boundary, wrong initial margin, fail-closed invalid/foreign writes, rounded multirow full table, brute-force comparison, equal directional norm, local bounded proposal.

## Нативный результат V630 — одинаковый восстановленный владелец, 52/52 source rows

| Режим | B4 A / B / U | U→AB A / B / U | Физические visits | Replay ticks |
|---|---:|---:|---:|---:|
| exact old scores | 12 / 0 / 0 | 12 / 1 / 0 | 46 | 566 |
| coupled matched-norm | 12 / 1 / 0 | 12 / 3 / 0 | 46 | 575 |

Знаменатели A=12, B=18, U=12. V629 fixed3 comparator: W после B4 и mixed hash совпали с exact V630, все свободные A/B/U сырые строки обеих стадий совпали. Внутри V630 одинаковые owner, wide X, initial W, ordered pair IDs, source radius и exact rollback проверены. Cross-run owner digest не объявляется идентичным (сравнивались W, признаки, labels и raw behavior).

Coupled B4: 38 proposal transactions, 4 нулевые шкалы, median scale 1.0; mixed: 61 proposal, 23 нулевые, median scale 0.05036. При полной проверке vocab 50 257 original floor shortfall B4 2.92e-9, mixed 0; сырые scores изменились до 1.13978 (это намеренная свобода margins, не exact score parity). Source memory сохранена. Получено +2 B после mixed при неизменных 12 A, но абсолютный B 3/18 остаётся слабым, U 0/12. Не заявляется общий прорыв или допуск в production.

Следующий приоритет — независимый новый seed 6291 с прежним full-vocab guard и тем же protocol. При подтверждении переход к direction-slab локализации: mixed блокирует 23/61 proposals, поэтому возможна польза от изменения направления вместо ослабления floors. Новый mathematical helper native_margin_slab_geometry.py: exact full-vocab row intervals, projection only on binding conflicting rows, feasible backtrack from certified exact reference; **4 синтетических теста**, без native integration. Связанная литература в [NEXT_RESEARCH.md](NEXT_RESEARCH.md).

## Тесты и доказательства
- 14 passed branch math/local suite, включая 4 slab checks.
- 368 passed + 11 subtests, 1 pytest/AnyIO warning на detached main d8bce5d с research overlay; native runtime untouched.
- [AGGREGATE.json](AGGREGATE.json) пересчитан верификатором из сырых JSON/NPZ текущего завершённого прогона. Exact control и coupled сравниваются в одном восстановленном владельце; не объединять прерванные измерения.
