# Blue Wave17A — наблюдаемые многомерные взаимодействия и тернарная спектральная геометрия

**База:** точная копия общего Wave16 `635879821aae99caf09a74582ff2cbde66fcccaf` в Blue `a7ff53067e2adf660e403601cae566d7b600fb8c`, родитель прежней Blue `e6b592a`. Нативное дерево `ce85da1d6e40ccfb031fd356759c4c2862b54cc0`. Все изменения исследовательские, не включают runtime/default. Синтетические внешние наблюдения записаны в реальный HKB/ExperienceCore; это не понимание открытого языка.

## 1. Новая геометрия приобретения

В общем Wave16 `read_alternatives` сохраняет заданные внешне коррелированные альтернативы; здесь зависимость **приобретается из наблюдений**, не из входного packet с правильным распределением. Отдельная независимая пара источников подтверждает полный совместный случай. Даже если HKB подтверждает каждую маргиналь по отдельности, без двух совместных свидетелей закон не строится. Один owner, текущие source pins, строго scope/context/role. FIT и CAL по различным group/identity, HELD в другом owner и не используется для выбора. Только дискретные тернарные вершины; неизвестные/soft/спорные сведения не превращаются в знание.

FIT ищет непересекающиеся блоки 1–3 через penalized likelihood (BIC), включая непосредственно тройки: чистая тернарная чётность/сумма по модулю 3 не видна из попарных маргиналей. CAL проверяет положительный нижний screening bound выигрыша над independent; включает strong full dense, выбирает более экономичный при сопоставимом CAL. Это эвристический admission, не статистическая гарантия. Результат — выдаваемый sealed predictive model, не вторичный фактический owner. Отказ при не наблюдавшейся комбинации cue, отсутствие подстановки целевого идентификатора. `conditional_joint` сохраняет зависимость внутри блоков. `refresh_fixed` перестраивает производные счётчики M с неизменной структурой Θ, требует тот же cohort и повторную CAL-квалификацию. Ревизия/отзыв делает старое чтение stale. Тест исправления одной записи показал изменение ровно одного блока счётчиков (L1=2), остальные идентичны; полное повторное чтение источников, не обещание дешёвой COW-оптимизации.

## 2. CPU: 3 независимых seed 11003/11027/11047 × 4 вида мира

В каждом 120 FIT, 48 CAL, 72 held независимых entities, 480 фактических HKB записей с двумя группами; 12 панелей, 5760 source records и 864 held masked predictions. Для каждого один неизвестный facet; оценка по данным отдельного HELD owner; модель не получает identity/ответ. Полноценный dense, pairwise, independent и одинаковый budget topology sham. `hypergraph_results.json` содержит точные отрицательные результаты, отказы и NLL (также uniform penalty при отказе).

| мир | выбранная архитектура | held exact argmax/216 | контроль |
|---|---|---:|---|
| независимые тройные зависимости | 52 параметра | 216 | independent 71, pairwise 69, dense 165 с 51 отказом, topology sham 67 с 4 отказами |
| попарные зависимости | 24 параметра pairwise | 216 | dense 210 с 6 отказами; не надо тройку |
| независимые | 12 параметров independent | 72 | случайный уровень; не создаёт лишние связи в 3/3 |
| полностью связанный мир | full dense 728 | 216 | triple 173; не выдавать блоки за универсальность |

Точная dense имеет больше используемой информации, но низкое покрытие support на разреженных данных. Показаны отказы и равномерный penalty, а не только accuracy на принятом подмножестве. Количество параметров — числа свободных вероятностных координат, не полная память owner.

## 3. Реальное многомерное вычисление: sparse Z₃ characters

`spectral.py`: тернарные произведения фаз с отдельным порядком взаимодействия. CAL выбирает число сопряжённых пар частот; DC=1; однородное shrink non-DC гарантирует неотрицательную вероятность. Не подменяет исходные counts, а даёт производное вероятностное представление. При чтении неизвестные оси суммируются занулением ненулевой частоты, наблюдаемые оси — фазовый множитель, target axes остаются в тензорном контуре. Прямой character contraction совпадает с явным inverse DFT (inverse FFT) до 1.4e−15 на held. Полный спектр точно восстанавливает counts probability до rounding; урезанный — статистическая аппроксимация, не lossless fact codec.

Свежие 11113/11117/11131 × 4 мира, 144 FIT+72 CAL+96 HELD, 624 HKB записи/панель (7488), 1152 held 1–3 неизвестных осей. Сравнение с exact count model, same-terms low-order и compressed flat numeric budget. Устойчивый полезный эффект **proper log-loss**, а не искусственный выбор одного из равных максимумов:

- Чистые тройки: NLL count 178.46, spectral 177.90, low-order 631.55, sparse flat 549.14; spectral unique correct 149/288 против count 188/288, ties 127 против19. **Нет выигрыша однозначного выбора.**
- 15% шум по целевому полю: NLL с uniform-refusal penalty 453.83→393.57 (−13.3%), low-order 636.03, sparse flat579.25; unique correct 143→118, ties21→125, 8 отказов обеих сторон. Нельзя использовать как усилитель точного ответа без confidence-контроля.
- Null оставляет independent structure; спектральный CAL часто выбирает почти uniform; точный ответ не оправдан (275 ties/288).
- Dense закономерность: NLL одинаков 0.3104, спектр полон (6552B vs dense counts5832B / sparse count90B), **NO-GO** для замены exact count. Прямой sparse contraction для dense существенно медленнее; явная small tensor contraction быстрее и должна быть сильным baseline.
- Numeric-only overhead: чистый parity 36–90B spectral vs432B dense counts/180B sparse counts; при шуме36–90 vs432/420–440. Однако exact evidence counts остаются, поэтому суммарный M+plan не уменьшается; реальный total storage gain **не доказан**. Встроенный source support check входит в measured runtime. Direct sparse contraction и dense rewrite совпадают при tie-aware score. Rehashed/replace forged plan, чужой scope, stale owner, noninteger cue, раздельные marginal-only witnesses отвергаются.

Внешний контекст: [Lee et al., UAI 2026](https://proceedings.mlr.press/v337/lee26b.html) — ограниченность pairwise assumptions на higher-order parity; [Jalali et al., AISTATS 2011](https://proceedings.mlr.press/v15/jalali11a/jalali11a.pdf) — group-sparse higher-order graphical models. Здесь отдельный source-attested proof of concept, не реализация или превосходство этих работ.

## 4. Реальный CPU Flat: независимая репликация Wave16

На текущем exact `ziwago` tree установлены официальные CPU Torch 2.9.1+cpu и исходные GPT2 vocab/merges с hash-проверкой. GPU недоступен. **600 actual physical ticks**, 3 native seed 10103/10111/10133; pristine owner hashes и все 45 native Router/Gate/Spikes/Mesh/L5 hashes совпадают с опубликованными Wave16 receipts. Агрегаты stock0/12 (отказы), bound10/12 vs Gram-sham9/12 Mesh, spikes4/12 vs6/12, native rollback/source revocation parity 3/3. Это физическая репликация, не learning gain. См. `wave16_baseline_replication.json`. Отрицательное/неубедительное различие сохранено.

`native_candidate.py` — новый заранее объявленный протокол 11213/11239, синтетическая скрытая тернарная связь из независимой M, отдельная lexical codebook в native teacher, 6 train +6 new formulation +6 new combination cases, 50257 vocab и learned EOS, stock/learned-geometry/whole-Gram/strong dense. Только actual pre-CA3 scope hook на текущем disposable owner. До запуска подтверждены 9/9 source predictions на обоих seed; это не native результат. Первая попытка native11213 остановилась на signature interaction evaluation_context (`learn` keyword), до завершённой генерации/обучения. Raw refusal сохранён, исправление только functools.wraps; повтор запущен. Отдельный native run/log и квалификация добавляются позже; без exact native full-vocab+EOS, dose и независимого второго seed — no promotion. Учитель не участвует в source producer, но source posterior — внешнее приобретённое знание, не endogenous acquisition внутри SLL.

## 5. Воспроизведение

Из корня pinned shared Wave16/нашей ветки:
```bash
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.blue_wave17_hypergraph.test_hypergraph experiments.knowledge_core_unification.blue_wave17_hypergraph.test_spectral -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_wave17_hypergraph.benchmark --out /tmp/blue17-hypergraph.json
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_wave17_hypergraph.spectral_benchmark --out /tmp/blue17-spectral.json
python -m experiments.knowledge_core_unification.global_merge.wave16_gram_native --assets <asset-root> --out /tmp/wave16-replication.json
python -m experiments.knowledge_core_unification.blue_wave17_hypergraph.native_candidate --seed 11213 --assets <asset-root> --out /tmp/blue17-native-11213.json
```
Test11/11 candidate on exact checkout; HKB103/103 + ExperienceCore2/2 on exact source-pinned selective dependencies. Native report above verified actual source/asset hashes. All research-only; main/shared/Orange untouched. Next step: source-qualified native expression, higher-order overlap (not disjoint block only), adaptive inference budget including RAM/journal and distribution calibration; optimize generalization without turning uncertain predictions into discrete facts.
