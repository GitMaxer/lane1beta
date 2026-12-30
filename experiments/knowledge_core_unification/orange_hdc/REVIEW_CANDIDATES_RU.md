# Orange HDC — кандидаты для ревью (рабочая сводка, не запрос merge)

Область: только экспериментальная ветка multidimensional-orange. Ни основной shared multidimensional, ни main не изменяются. Числа ниже относятся к конкретным зафиксированным CPU-экспериментам и не являются доказательством производительности целого организма, энергопотребления или человеческого языка.

## 1. Наиболее квалифицированные инженерные кандидаты

| Пакет | Что проверено | Что необходимо до production |
|---|---|---|
| HDC182,193–195: палитра + журнал точного восстановления W | 4.50 МБ для математического восстановления трёх W, 67 реальных credit receipts, побитово совпадающие pre/post score и исходные W-пины; 10.82с cold replay; source/parent/report pin отказ | Не восстановление организма или физической памяти. Связать с жизненным циклом текущих source-records, независимыми seed и полным восстановлением; HDC194 взамен памяти может проиграть по времени. |
| HDC192/197: immutable aligned read | 45 архивных score rows точны; 1.43–1.83× против уже загруженной плотной W; реальный BPE/физический компонент 4/4 scores+state, 1.71× median full guarded fixture read | Прямая целостность actual owner/source, полная нативная генерация на фиксированном post-training root, guard/RSS/throughput and CPU profiles; полный W остаётся для обучения. |
| HDC196/199: полная историческая зависимость частного банка | Реальные source/fact registries 4 sources, relevant revoke blocks, unrelated preserves; actual physical component 2 distinct sources, отказ до нового tick, точный rollback bank metadata/columns | Не переносить stale historical private W как current knowledge. Связать с версионированием native owner, lifecycle, concurrency, архивами и конфликтами; strict optional, не default. |
| HDC156/157: exact source-bounded DHT | 12× меньше geometric candidates в одном шестизапросном panel; 72→66 physical ticks with equal observed source/output (но не exact trajectory) | Реальная independent multi-owner retention, unknown negatives, source lease lifecycle; без утверждений о полной энергоэффективности. |

## 2. Главная научная линия: различимость кода и физический дрейф

- [HDC174](HDC174_REPORT.md): реальный source-private W, 12 actual teacher lessons, B6/6→OFF0/6→ON6/6; common W exact, но A6→3. Причинное доказательство работы частного банка, не решение забывания.
- [HDC189](HDC189_REPORT.md): 67 actual update receipts восстановлены побитово, у потерянного старого первого токена ~81% падения target-vs-rival margin в transition, не в population (который доминирует в общей норме feature drift). Два механизма хранения, один seed.
- [HDC201](HDC201_REPORT.md): exact actual native ONSET transition на 12/12 observations, квадрат нормированной проекции теряет ориентацию; локальный Jacobian и математическая чувствительность проверены.
- [HDC202](HDC202_REPORT.md): detached counterfactual equal recorded budget, старый первый токен3→6/6 и новый6/6; missing actual EOS positions не реконструировались. Это не доказанные новые свободные ответы. HDC204 у конкретной native basis orthogonal cosine .339→.003 при signed-linear, actual within-source .989→.993.
- HDC205 — подготовлена native signed-linear проверка на независимом challenge seed9081, известном исходном failure A3/B6, обязательный исходный root и строгий A6 admission, затем настоящий B3 и EOS. Не default.
- HDC185/190/200 — actual source-current cue preparation, выбор по TRAIN geometry и full-vocab score distance, matched physical sham; shadow победителя без новых решений. Не подмена признаков или логитов.
- HDC165 — независимый реальный owner16501: исходные source/position arms не изменили strict3/6, actual matched position teacher3/6 vs incompatible horizon1/6, исходные3/6, untouched3/8→0/8. Actual source cue/votes omission held pre3/6 unchanged; post1/6→2/6. Root exact, independent verifier passed: положительной необходимой causal role позиционной памяти в текущей речи не показано. HDC205 signed ONSET actual started.

## 3. Сохранённые отрицательные результаты

- HDC86 actual phase+slab no gain, A3/6 во всех arms и B0/6 phase vs B6/6 sham, однако represented norm difference5.336% нарушает установленный5% gate. Не causal equal-dose verdict, не default.
- HDC191 exact storage без prepared aligned tiles проигрывает direct already resident full W по score latency; HDC194 compact replay экономит logical bytes, но исходный concurrent benchmark медленнее dense. HDC195 холодный архив сравнивать по одинаковым затратам source initialization.
- HDC176 cross-owner conformal qualification слабая, exact source authority не заменять геометрией.
- HDC206 миграционный residual all variants restores archived first6/6, но 256-D residual actual norm почти2× native full, signed-specific difference не показан; HDC207 matched represented norm .04840249: оба варианта восстанавливают archived first-token 6/6 с той же матрицей, signed-specific benefit не доказан, residual 9288 B vs full 18648 B, min margin .04181 vs .10; не live.

## 4. Приоритет интеграции

Сначала разделить точные архивные и read-only компоненты на небольшие review packages с independently qualified receiver, source dependency and rollback contracts, отдельными fixtures. Затем отдельно научные native-кандидаты, которые проходят независимые физические, source-current и full-vocabulary generation gates. Не переносить synthetic/archived first-score или same-owner wrapper evidence как доказательство способности к автономной речи. Следующий настоящий gate: новые факты + сохранение A + naturally correct EOS + unknown/conflict abstention на новых независимых организмах, целевое CPU/GPU/RSS/energy измерение отдельно.

## 5. Дополнительные инженерные варианты (08:50 UTC)

HDC209 exact compact phase snapshot chain360.5kB сверх исходной палитры; реальный paired restore4.27s vs full credit replay19.56s, но нет истории teacher credit. HDC211 hybrid A snapshot + B credit suffix231.7kB, 21 оригинальный B scored update, точные три W; paired replay5.10s vs full9.26s. Три контракта хранения явно различаются: полный математический журнал, гибрид, быстрые snapshots. HDC210 аналитический signed tight-frame/isometric HDC, max cosine error ~4e−7 vs native random .209; геометрическая точность не гарантирует semantic readout или отсутствие source-mask коллизий. Следующий native HDC205 — обычный signed-linear, не менять его заранее.

HDC216/217 расширили exact snapshot chain до 13 фактических нативных W (A + 12 записей частного банка). 52/52 сбалансированных полноразмерных seek digest exact: stride1 4.01MB +1 frame; stride4 1.36MB среднее2.38/worst4; stride8 .719MB 3.92/worst8; stride13 .399MB 7/worst13. Сверх общей палитры; не все физические состояния/история. HDC218 actual shared Wave10 immutable production ziwago tree exact, 49 peer RFC17–20 abstract operator tests pass, no merge; source-position semantic research complements actual HDC165 but not native output proof.

HDC219 — clean-process paired verification and actual fresh artifact reproduction, exact pins for full-history HDC195/212. [Review card](FULL_HISTORY_PROJECTOR_REVIEW_CARD.md) documents exact original BPE assets, checked-in native report, generator, clean source imports and CPU profile, not whole-owner checkpoint. HDC211 hybrid and HDC217 seek remain separate history coverage.

HDC198 независимый реальный owner16501: точный initial palette и 62/62 actual scored updates (48 base +7 horizon +7 position), dense/compact оба совпадают с независимо записанными native trained W. Это независимая арифметическая квалификация, не новое доказательство свободной речи; HDC165 terminal retained selected3/6 but untouched0/8, omission не ухудшает held.

HDC221: подготовлен local actual raw-square / magnitude-only / signed-linear contrast. Три одинаковых actual source/BPE/native fixture начала имеют exact raw feature/basis/W/frame ticks; оригинальный код возвращает неизменный tensor, unsigned bit-exact abs(signed), все три выполняют native full-vocab predict и реальный local credit. Один новый компонентный тест плюс три imported tests, 4/4 PASS. Не языковая квалификация; следующий пререгистрированный full fresh three-arm test нужен для выделения вклада ориентации отдельно от снятия квадратной нелинейности.

HDC205 terminal historical challenge seed9081: actual signed A6 6/6, B1 A6/B3 vs raw A3/B3, B3 A6/B6 vs raw A3/B6; fixed final owner/W OFF A0/B3 → ON exact A6/B6; common and outer root exact, independent BPE/source/score/EOS verifier PASS. 0/5 learned refusals, one selected historical challenge, same physical teacher ticks192+96, not equal realized weight norm or energy. HDC220 exact 137/137 actual scored updates +267/267 archived eventful full-score rows; detached first-feature×W full interaction (raw/raw9, raw W/signed f9, signed W/raw f3, signed/signed12). Three formerly lost Ada/EOS first margins +.037, feature contribution +.138 vs W −.101. This supports code/physiology × learned readout interaction, not sign alone. Do not enable native default before HDC221 fresh three-arm tests and independent unknown/conflict gates.

HDC26 seed9111 terminal: before unknown training known12/12, held unknown0/8, afterward control and separate epistemic namespace both known9/12, TRAIN unknown10/10, held unknown8/8, C0/2. Epistemic reaches 10/10+8/8 in one wave vs control8/10+7/8, teacher ticks equal160 and scored33 in each two-wave arm, summed update norm −31.10%. Exact common/outer root, independent585 score rows/286 BPE receipts. No final retention improvement, not default and not open-world fact inference. Separate owner from HDC205; cannot combine scores as one successful organism.
