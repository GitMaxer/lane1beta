# Точный checkpoint источника и независимой M — исследовательский прототип

**Зачем:** после фактического приобретения или изменения M не потерять локальную геометрию, происхождение и состояние `pending`; восстановление из одного source journal заново планирует страницы и может изменять их поколения. Checkpoint — отдельный интерфейс сохранения, не активация в native ядре, не замена Atlas и не модель обучения.

`capture()` хранит канонический журнал наблюдений/отзывов, явную политику stock/hybrid/budget, exact numeric page bytes и их directed slot masks/proofs, source epoch/directory и pinned generation. `restore()` требует независимо удержанный SHA256 всего checkpoint; это проверка целостности и выбранной версии, **не подпись, не авторизация чужих источников и не самостоятельное доказательство свежести**. Внешний доверенный владелец выбирает, какой checkpoint актуален; старый артефакт с собственным валидным хешем не блокируется без более свежего ожидаемого pin. Никаких pickle, кода из данных, сетевого/дискового автоматического доступа или скрытой перезаписи. Данные в JSON, сигналы base64 только как точные числовые bytes, ограниченный размер (64MiB, журнал 16MiB). Предназначено только для доверенного checkpoint собственного владельца. Публичный артефакт здесь не содержит checkpoint реальных организмов.

### Важная граница pending
Если источник уже committed, но hard budget не допустил новую M, сохраняются точный предыдущий M и текущий полный журнал, exact typed batch исходных операций и их precondition/proofs. Восстановление сначала повторяет предыдущий journal и полностью проверяет прежнюю M, затем воспроизводит фактическую транзакцию через Guard/Gate **без вызова resume**. Старое M немедленно retired; factual source read доступен, геометрия и предложения pending. `resume()` или сознательная миграция затем идут тем же путем. Идемпотентный replay и неканонические исходные пакеты сохраняют собственный SHA; журнальные записи каноничны. Не предлагается восстановление неизвестной незавершенной транзакции: точный batch обязателен. Prepared-but-uncommitted Gate закрывает capture. Механизм сохраняет состояние в памяти и сериализованный объект, не готовая crash-safe файловая БД; внешний storage обеспечивает atomic durable write и trusted latest SHA.

### Проверка
8/8 focused тестов: три codecs, acquisition/revision/revoke, exact prior numeric bytes + reissued owner source, byte-identical recapture and subsequent source change; pending hard budget с повторным отказом и последующей миграцией/отзывом; actual duplicate replay/noncanonical request; полностью пересчитанный hash пропущенной страницы отклоняется полной сверкой источника; wrong external SHA/old snapshot; pending forged proof; same M+directory при новой epoch. Full `BodyInterface`/Gate bootstrap проверяет все записи и фактическую декодированную геометрию, а не только внешний hash.

6 независимых synthetic worlds (два на codec, 24/48 адресов) × 4 жизненных фазы; 912/912 полных read frames и 24/24 multi-route proposals точны после восстановления, `capture(restored)` байт-в-байт. При cold rebuild из одного журнала factual receipts и ordinal rows совпадают, но точное M generation совпало только 18/24 раз. Это не потеря знания в холодном replay; это разные layout/числовые bytes. Exact checkpoint полезен там, где важно продолжить идентичную геометрию и строгий causal replay, при цене дополнительного сериализованного места.

| Codec / corpus | Exact checkpoint B | Source journal B | Capture ms | Exact restore ms | Cold restore ms | Cold gen exact | Cold read frame exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock 24 | 45258 | 31179 | 6.36 | 42.26 | 59.11 | 4/4 | 104/104 |
| stock 48 | 86348 | 59316 | 7.64 | 108.47 | 154.32 | 4/4 | 200/200 |
| hybrid 24 | 43744 | 31125 | 6.28 | 42.59 | 72.89 | 1/4 | 26/104 |
| hybrid 48 | 83428 | 59180 | 8.64 | 75.47 | 107.89 | 1/4 | 50/200 |
| budget 24 | 40900 | 31065 | 5.05 | 40.13 | 3556.03 | 4/4 | 104/104 |
| budget 48 | 77926 | 59201 | 12.52 | 90.93 | 16298.21 | 4/4 | 200/200 |

Медианы 4 фаз в одном мире; CPU, одиночный процесс с OPENBLAS_NUM_THREADS=1, без GPU, не статистика независимых нативных организмов. Exact restore включает полный source replay+complete issue, cold включает новый M planner+issue. Не сравнение с compact sole M (у него другой carrier; следующий gate).

Reproduce from repository root: `OPENBLAS_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.purple_hkb_checkpoint_jan01.test_checkpoint`; `OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.purple_hkb_checkpoint_jan01.benchmark`. No runtime default or native changes.
