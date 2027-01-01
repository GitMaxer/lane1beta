# BLUE — точная канонизация чистых дискретных операторных программ

## Что реализовано и граница применимости

`canonical_operator_paths.py`: оператор задан **целыми** `p_j` (перестановка) и `b_j (mod B)` (фазовый сдвиг на дискретной сетке, gain=1), с явно декларированным `B`. Композиция self→other: `p'=p_self[p_other]`, `b'=(b_self[p_other]+b_other) mod B`. Inverse точен в целочисленной алгебре. Канонический ключ — width/B и два little-endian uint32 массива; exact equality проверяет все байты, не SHA alone и не близость cosine. B допускается до 2³¹−1, сложение uint32 не переполняется. `GridTransform` bytes-backed immutable; округление непрерывной фазы не считается свидетельством сетки. Можно проверить только уже предъявленную explicit integer declaration и детерминистическое bitwise-зеркало `PhasePermutation`, иначе оператор отклонён. Произвольный learned continuous `PhasePermutation`, `LocalUnitary`, latent/variable/grown chart не сливаются по приблизительному совпадению. Для complex float реализация лишь математически эквивалентна с округлением; **побитовый** результат относится к timing events (индексы/время/amplitude codes), не complex output.

`CanonicalPathIndex` обслуживает только явно `PureProgram` — каждое действие чисто алгебраическое и задано immutable `GridBank`. Scope = bank/source/model generation + monotonically advanced effect segment. `native_tick`, `zap_observation`, `reward`, `authority`, opaque effect запрещены внутри pure program и требуют `boundary()`; это инвалидирует выданные handles, численный и prefix cache. Revision bank также создаёт границу, даже ошибочно повторённая та же generation инвалидируется; переполнение ledger при границе fail-closed. **Индекс не наблюдает внешнего clock сам**: caller обязан уведомлять о границах. `apply(receipt,...)`/`apply_events(receipt,...)` перепроверяют issued identity/current scope. Уже извлечённый detached математический `GridTransform` остаётся математическим объектом, а не capability to execute or factual authority.

Разные упорядоченные слова с точным одинаковым трансформом могут ссылаться на один numeric object **только в этой чистой области**, но каждое действительное предложение сохраняет отдельный PathReceipt (ordered names, original declared path cost, evidence tag, scope/source/model, numeric id, issued id); execution_permitted=False. Reward/evidence/authority/physical history никогда не переносятся между словами. Нельзя стирать траекторию реального организма из-за совпадения финальной геометрии, и нельзя объединять HKB-факты. Explicit bounds: max depth/cost, distinct transforms, receipt count, compact numeric bytes; Python metadata дополнительно ограничена количеством/длиной receipts, а не притворяется включённой в compact payload. SHA receipt служит fingerprint для аудита; словарь использует exact full bytes или tuples.

`bounded_search` гуляет по состояниям transform и **Pareto(depth,cost)**, а не только cheapest path. Если два слова имеют одинаковый чистый transform и одно не хуже по глубине и стоимости, любой тот же suffix из другого слова воспроизводим из первого не дороже/не глубже. Поэтому допустимо численно не разворачивать dominated prefix. Дешёвый длинный путь не подавляет короткий дорогой при ограничении длины: unit-test A=shift2 cost5, B=shift1 cost1 сохраняет два Pareto labels для shift2 (depth1,cost5 и depth2,cost2) и достижимость shift4=AA. Это утверждение требовательно к отсутствию side effects. При cap попыток/labels/distinct выдаётся явно partial, не доказанное отсутствие прочих состояний. Сохраняется provenance **только реально рассматривавшихся слов**, не автоматически выведенных, не исполненных эквивалентных префиксов.

## Сравнение поиска

4 независимых seed 13861/13873/13877/13879, 4 семейства (commuting diagonal, noncommuting local, cyclic/reversal, random full monomial), 3 конфигурации 4ops/depth5/cost10, 6ops/depth5/cost12, 8ops/depth7/cost16. Все mode получают один immutable bank с положительными целыми cost и cap24000 candidate transitions, cap24001 labels/distinct incl identity; 48 условий. Strong typed baseline использует точный Python tuple `(p,b)`, не текстовое сравнение или приблизительный cosine; exhaustive также инкрементально композирует prefix, а не искусственно recomputes every word. `hashed` — компактный байтовый ключ и integer NumPy composition.

- Hash и typed: **48/48 identical Pareto frontiers и representatives**, attempts совпадают; 44/48 complete. Exhaustive: 32/48 complete, все 32 общих complete frontier совпали точно. На 12 структурных 8-op conditions exhaustive capped, canonical complete; все частичные exhaustive states входят в canonical. На 4 random8 условиях обе схемы capped (никакого доказательства полного пространства).
- При равном 24000 cap на каждом из четырёх seed для 8 ops:

| Закон | Distinct canonical (вкл.identity) | Distinct exhaustive | Canonical attempts, aggregate | Exhaustive attempts |
|---|---:|---:|---:|---:|
| commuting |1097|512|6308|96000|
| noncommuting |4394|1943|27624|96000|
| cyclic |744|460|5051|96000|
| random |96004|96004|96000|96000|

Для noncommuting8 100/112 пар операторов реально не коммутируют, A→B и B→A различаются их integer transform. У commuting все пары коммутируют, численное совпадение не объявляется совпадением свидетельств. Точные event audits: **1511/1511** compiled vs ordered events (включая sparse indices, time bins, amplitude codes), 1511/1511 inverse restore; float relative parity max 5.13e−15. Adversarial B=2147483647: два разных целочисленных оператора дают cosine .9999999999999998 (~5.17e−10 relative float difference), но ключи отличны. Noisy non-grid and gain mismatch refused; arbitrary continuous unitary refused.

## Стоимость ключа и сильный typed control

Суммарные CPU seconds по 12 условиям каждого семейства (два временных прогона и median на условие, warmup обоих backend; подробный trace отдельно, не включён в сравнение):

| Семейство | hashed | typed | exhaustive |
|---|---:|---:|---:|
| commuting |.0350|.0336|.6649|
| noncommuting |.1396|.1323|.6731|
| cyclic |.0302|.0288|.6476|
| random |.7999|1.2048|1.2088|

Выигрыш в объёме поиска — от **самой точной канонической алгебры**, одинаковый относительно typed. Hash слегка медленнее на структурированных законах, быстрее (~1.51×) на free-like random, где почти нет численного слияния. Python key size (`sys.getsizeof`, recursively unique Python objects, excludes dict values/header, payload to compare separately) 42.19 MB hashed vs92.09 MB typed суммарно по независимым условиям, около −54%; это не RSS и не единственная память процесса; логический serialized transform width32 bin key 264 B у обоих. Search roots и retries accounted отдельно.

24 000 независимых admissions (4 laws × 4 seeds ×1500) с одинаковой последовательностью имён/authority tag, 18 145 numeric hits, 5855 distinct numeric transforms aggregate. Полное сравнение receipts hashed vs typed совпало по ordered path, cost, numeric id, evidence, transform SHA, cache hit; одно и то же numeric object возвращается для эквивалентных слов, но отдельные receipts остаются. На 80 explicit effect boundaries и16 revisions **в каждом backend** stale prior handle отказан, не использован старый numeric cache. Hint: index admission с exact-word cache, без optional prefix reuse (для сравнения первоначального backend): hashed total416.29ms vs typed349.21ms; горячий checked lookup hashed3.31ms vs typed7.07ms. Key-size estimate hashed1.739 MB vs typed3.808 MB. **Нет универсального преимущества hashed over strong typed.**

## Дополнительная оптимизация: admitted-prefix reuse

Новый безопасный path compiler не композирует заново уже действительно admitted pure prefix. Он ищет самый длинный префикс среди существующих word→canonical keys в том же segment; дополнительного численного cache нет; произнесённые path cost и отдельные evidence receipts не изменены. На boundary prefix cache очищается. Prefix compile savings считаются отдельно от exact-word hits, даже если итоговый новый transform совпал с уже существующим через другой порядок.

4 отдельные seeds13883/13897/13901/13907 × 4 закона ×2 workload, 1500 admissions в условии, 24 000 слов на workload. У всех 4 режимов (typed/hashed × prefix on/off) одинаковые полные path receipts, logical payload bytes, counts and numeric hits. Измеренный compile work:

| Workload | baseline composition steps | prefix reuse steps | reduction | Hash median sum ms off→on | Typed median sum ms off→on |
|---|---:|---:|---:|---:|---:|
| random word proposals |98988|66326|33.0%|408.45→302.07|306.40→234.96|
| prefix-rich proposals |99121|18508|81.3%|412.80→147.91|291.36→136.73|

Exact-word reuse отдельно сэкономил 8916/8751 шагов у обоих режимов. Все 48 000 word receipts идентичны; 0 дополнительных canonical numeric payload. Результат показывает пользу повторного использования уже допущенных чистых вычислений в динамически открываемых путях, но не ускорение физических тиков. Typed и здесь остаётся сильным/быстрым; выбор representation по реальному profiling.

## Воспроизведение

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest experiments.knowledge_core_unification.blue_operator_engine.test_canonical_operator_paths -q
M=experiments.knowledge_core_unification.blue_operator_engine.benchmark_canonical_operator_paths
python -m "$M" --seeds 13861 13873 13877 13879 --output /tmp/canonical.json.xz
python -m "$M" --seeds 13883 13897 13901 13907 --prefix-audit --output /tmp/prefix.json.xz
```

11/11 unit tests. Compressed evidence `canonical_operator_paths_evidence.json.xz` and `_prefix.json.xz`: every reproducible integer bank transform exact key, costs, declared scopes, per-condition frontier SHA, bounded result/partial status, exact event probes, full attempted-word trace on first-seed/4-op panel (1039 canonical and 4476 exhaustive actual words), all ordered receipt/evidence records on first-seed admission panel and ledger hashes for every other seed, raw timing trials and prefix counters. No GPU, 0 physical ticks, no HKB factual writes. Exact canonicalizer is useful **only as pure numerical engine**; no integration as native recurrence deduplication. Use strong typed canonical baseline by default where faster, compact hashed where scale/memory demonstrates advantage, and share safe admitted-prefix optimization across both.
