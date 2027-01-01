# Purple: source-complete инкрементальная выдача HKB

Точная база: 7d94e4dc7c1484c9c79a02d1897b50861814a090. Не меняет
runtime и исходный KnowledgeBody/Atlas/CompleteSeal; весь эксперимент
в отдельном каталоге. Предыдущий `purple_delta_source_20270101/persistent.py`
использован только как persistent path-copy tree. Native Flat/SLL/Mesh,
свободная речь/EOS не проверялись.

## 1. Самостоятельная проверка источников

`inventory.py::validate_atlas_inventory(owner)` — **не меняет owner,
не использует gate или Merkle tree**. Тест отдельно воспроизводит удаление
строки из реального Atlas event index: original CompleteSeal в указанной
базе удаётся выдать после согласованного исключения конкурента из M,
поскольку фактический запрос теперь видит недостаточно независимых
свидетельств, хотя _active/_postings всё ещё совпадают. Это не внешняя
атака на добросовестный процесс, а проба повреждения внутреннего индекса.

Новая проверка независимо устанавливает:

- точный набор live source IDs в KnowledgeBody и Atlas, идентичность
  текущего Pin и head;
- raw SHA, typed claim SHA, parse реального raw source равен аннотации
  владельца, заново построенный typed Source равен текущей записи Atlas;
- точные postings, event counts, source members и отсутствие лишнего
  event index;
- для каждого event, точный набор текущих source IDs/pins и именно
  исходные объекты Event evidence, а не другой observation с тем же pin.
  Функция `validate_event_witnesses(owner,event_id,source_ids)` отдельно
  пригодна для локальной проверки.

Helper возвращает только incidence metadata, не значения геометрии.
7/7 standalone tests: read-only invariant, missing witness/key, displaced
object, raw annotation mismatch, missing active source, member count.
Медиана трёх CPU повторов на настоящих HKB synthetic owners: 96 active
receipts 7.6–8.0 ms; 384 29.5–29.8 ms; 1024 79.7–82.4 ms.
`inventory_results.json` содержит также время исходного factual scan и
full issue. Этот helper можно применять независимо до CompleteSeal,
используя возвращённые postings для устранения повторного active scan.

## 2. Требуемый договор инкрементального источника

Без эксклюзивного пути source writes невозможно доказать, что внешняя
изменяемая _active/_postings запись не пропустила конкурента вне dirty
набора. Поэтому новая `Gate` принимает **только** owner под явным
договором эксклюзивного in-process CAS. Bootstrap: действительный
CompleteSeal и независимый строгий helper выше; если прежний CompleteSeal
уже выдан и current, можно передать `prior=...` и избежать повторного
декодирования фактов (metadata helper всё равно запускается).

- Экспериментальные guarded owner maps отслеживают обычные top/nested
  mutation paths _active, _postings, _members, _counts; журнал append-only.
  Atlas source/index/head/anchor/schemas/maps охраняются immutable views,
  owner/epoch/политика/история проверяются по идентичности. Первичная
  оболочка отсоединяет старые доступные mutable aliases.
- Prepare сохраняет неизменяемые упорядоченные операции и конкретную
  старую выдачу. Только тот же объект Plan и тот же current owner/head
  допускаются к commit. Отменённый, повторно использованный, поддельный,
  переставленный план отказан.
- Actual KnowledgeBody.write/revoke использует expected_prior и текущие
  Atlas receipts. Локальный undo log guarded maps/sets и старые immutable
  Atlas references восстанавливают owner после неполной операции
  (включая epoch, history, raw_bytes, active/postings и journal).
  Optional chart cache очищается на rollback, его содержимое не факт.
  После успешного commit предыдущая выдача уже stale, новая появится
  только после проверки нового кандидата. Неверный кандидат не
  авторизует выдачу; pending можно проверить правильной страницей.
- Свидетельство delta строится самим Gate от реальных old/new
  source rows, не от заявленного вызывающим dirty списка. Expected
  postings and reverse event→prefix/source метаданные включают
  **всю** event-связность: новая конфликтующая группа из другого
  контекста может инвалидировать существующее знание за пределом
  непосредственного ключа операции. Валидируются изменённые incidence,
  exact event witness membership и counts. Незатронутые исходные
  descriptors остаются из ранее выданной полного поколения.
- Sparse Merkle bucket directory хранит только key/mask/proof, а
  не точные field values. Кандидат начинает от старой полной
  directory: исчезнувшие страницы снимают свои descriptors, новые
  добавляются с проверкой дубликатов, source pin и точного decoded
  поля против актуального factual. Старые неизменённые страницы
  проверяются независимым ранее выданным хэшем codec/slots/signal;
  их поля повторно не декодируются. Candidate directory root обязан
  совпасть с trusted source delta root. Непредставленный конкурент
  или переподписанное подавленное поле остаются отказом.
- Поддержаны stock, Hybrid и Budget memory layouts; immutable class,
  page codec, width/geometry/budget/policy фиксируются в договоре.
  Query adapter только stock, candidate-only HKB read, никаких
  разрешений на запись или действие из геометрической гипотезы.

**Граница доказательства:** hooks управляют только обычными Python
mutation paths. Код в доверенном процессе может обойти их вызовом
методов базового dict, подменой атрибутов Gate или рефлексией. Это
не внешняя криптографическая подпись, не защита от исполнения
враждебного Python, не доказанная многопоточная lock-free транзакция.
Atlas уже привязан к execution/owner. Native adapter должен
обеспечить exclusive owner and CAS; если этого нельзя гарантировать,
переходить к fresh exact full issuance, а не принимать dirty hint.
Прямой обычный вне-gate owner.write может успеть изменить Atlas перед
запретом guarded map; owner становится poisoned/stale, не выдаётся
новая сертификация, требуется recovery/full issue. Только gate-managed
transaction имеет проверенный rollback. Произвольный внешний
immutable source replacement не поддержан. При нарушении guard не
автоматически «лечить» snapshot.

## 3. Проверка полного и инкрементального пути

Шесть fresh seeds 268301,303,307,309,313,317; actual bound_world
KnowledgeBody/Atlas, 48/192/512 адресов, 256/512D. Stock и Hybrid
проверены на тех же семенах и источниках (paired, не 12 независимых
организмов). Два отдельных owner экземпляра на каждый arm, одинаковые
actual write/revoke packets. Шесть операций: same-mask revision,
changed-mask revision, new duplicate, revoke duplicate, cross-context
conflict, revoke cross-context. **72/72** complete generation
проверки, 18 048/18 048 проверок адресов полного inventory
(повторяющиеся связанные проверки, не независимые записи).
В каждом шаге:
1. delta directory map совпала с fresh full `_source_inventory` точь-в-точь;
2. вычисленный оригинальный full directory SHA совпал с CompleteSeal
   другой копии owner;
3. old complete issue invalid после source mutation.

Timing: отдельно source writes/commit (delta включает witness
construction), actual Memory.refresh (в обоих случаях полный source
обход), full/delta issuance. Strict full additionally invokes exact
standalone helper на каждом шаге, затем не изменённый published
CompleteSeal; это **не** оптимизированная совмещённая реализация,
двойной обход можно устранить использованием helper metadata.
Сравнение с прежним published full (без helper) также сохранено.

| 36 связанных операций на каждый layout | Published full total | Strict full total | Delta total |
|---|---:|---:|---:|
| Stock | 11 714 ms | 13 294 ms | 7083 ms |
| Hybrid | 6760 ms | 8409 ms | 2058 ms |

Stock сокращает total относительно published full на 39.5%, Hybrid
на 69.6%. Strict full экономия 46.7%/75.5% соответственно.
Delta source+вся witness construction 200 ms stock / 270 ms Hybrid
суммарно; delta-issue 3212/385 ms против published full-issue
7849/5331ms. Delta вызвал source factual только для 78 affected
prefixes на каждый layout, дополнительно recertification changed pages:
3392 stock / 366 Hybrid. Actual Memory.refresh остаётся полным
обходом, не утверждается локальность всей системы.

На n512, 512D Hybrid, total strict 3079→618 ms (~79.9%),
published 2550→618 ms. Stock strict 5102→2614 ms. Разница:
вставка нового конкурента и отзыв stock перераскладывают все 32
страницы, delta заново сертифицирует 513/512 полей и иногда
проигрывает полному выпуску. Hybrid сохраняет 31 страницу,
сертифицирует только одну новую/изменённую страницу (17/16 полей).
На 256D n512 Hybrid повторно использует 63 страницы, проверяет
9/8 полей при insert/revoke; stock заново строит 64.
Это архитектурная причина выбора stable layout, а не только
ускорение математического decode.

Bootstrap дороже full published: n512/256D stock ~403 vs268 ms
(строгая full356 ms), Hybrid ~471 vs349 ms (strict522 ms, шум
timing). Нужен прежний owner-complete seal, не бесплатное
создание с нуля. Дополнительная metadata тоже не бесплатна:
пример n512/256D, компактное JSON представление directory 74028 B,
независимые incidence/event/source records 240256 B, 1205 Merkle
nodes (минимум 32 B digest/node), 4096 B page pins, Python
object overhead не измерялся. No memory savings claim.

## 4. Adversarial regressions

17 gate tests + 7 standalone tests = **24/24**. Rehashed omitted и
suppressed competitor отказаны, настоящий ambiguous результат
сохраняется. Forged dirty list/token, stale/foreign owner, old
candidate после source change, отмена и переигрывание плана,
частичная транзакция с ошибочным вторым revision (полный actual
Atlas rollback), другая контекстная версия event, revoke, внешняя
top/nested posting removal, прямая Atlas map replacement, прямой
вне-gate write, предbootstrap спрятанное Atlas evidence, corrupted
event count, retained prebootstrap aliases, journal mutation,
Hybrid/Budget layouts, старый page payload tampering и bootstrap
from existing CompleteSeal.

Отчёты: `results.json` (strict и published full / delta),
`inventory_results.json` (самостоятельный helper);
`results_pre_full_source_helper.json` и `results_published_baseline.json`
— ранее измеренные диагностики, не выдавать за текущую конфигурацию.
Финальные тесты включают усиленную проверку page class/layout,
тайминги измерены непосредственно перед этим небольшим guard
(на тех же допустимых страницах). Native tests отсутствуют.

Запуск:
```bash
export OPENBLAS_NUM_THREADS=1
p=experiments.knowledge_core_unification.purple_hkb_delta_issuance_jan01
python -m unittest -q "$p.test_inventory" "$p.test_delta_issue"
python -m "$p.inventory_bench"
python -m "$p.bench"
```

**Рекомендация**: standalone strict Atlas/source completeness helper
полезен независимо от инкрементальной схемы; интегрировать в
полный issuer после проверки root. Trusted delta gate только
экспериментальная архитектура, особенно с Hybrid stable pages.
До runtime нужны публичный immutable Atlas mutation contract,
внешний CAS/rollback и тесты native organism. 
