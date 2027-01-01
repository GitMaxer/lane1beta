# Collision-aware typed TensorSketch: роль важнее оптимизации общей коллизии

**Итог: сильнейший новый структурный кандидат — role-injective signed hash, не безусловная FIT-оптимизация коллизий.** При том же 64D→256/512 output budget и той же полезной памяти/работе одиночного TensorSketch устраняется гарантированная потеря ранга от слияния координат внутри роли. FIT covariance иногда даёт дополнительный выигрыш геометрии, но не гарантирует улучшения retrieval по сравнению с простой инъективной геометрией. Ни один новый hash не должен менять уже обученный native owner под прежним generation pin.

## Геометрический механизм и критерий

64D делится на object24, relation24, context16. Три pair outer blocks имеют 576+384+384=1344 координат. Общий выход **256=(128,64,64)** либо **512=(256,128,128)**, не 3×256/512. Каждый pair hash `H(i,j)=(h_left(i)+h_right(j)) mod m`, sign `s_left(i)s_right(j)`. Суммарная signed outer projection сохраняет только скетч, не гарантированно обратимый полный тензор.

Для фиксированного ненулевого a отображение b→S(a⊗b) линейное: его столбец для j — сдвиг подписанного CountSketch(a) на `h_right(j)` с множителем `s_right(j)`. Если h_right(j)=h_right(k), два столбца **всегда** совпадают или имеют противоположный знак, независимо от обучения a. Значит глобальная оптимизация загруженности product buckets сама по себе может уничтожить ролевое различение. Обычный mixed-radix wrap действительно достигает практически минимальной глобальной коллизии, но `h_left(i)=i*q mod m` при общих делителях m/q регулярно повторяется внутри роли.

Новая статическая схема: инъективные h_left/h_right, для balanced-кандидата выбрать взаимно простой с m относительный stride по **глобальной** коллизии без FIT/labels, независимые перестановки и знаки. На 256 global colliding product-coordinate pairs 2972 против 2944 у mixed-radix; на512 1178 против1152. Небольшое увеличение глобальных коллизий предотвращает гарантированные ролевые алиасы. Дополнительная FIT оптимизация может менять только перестановки/назначение в неиспользуемый hash slot, сохраняя инъективность.

**Не теорема универсальной обратимости.** Explicit adversarial test при инъективных h_left/h_right: m64, a имеет равные ненулевые значения на hash0 и32, два right hash0/32 приводят к одинаковым столбцам circular convolution, rank15/16. Структурный дубликат role hash устранён, но возможны другие вырождения свёртки. Доказательство/численный receipt `collision_hash_rank_counterexample.json`; никаких методов unbinding не решали, только SVD линейного отображения при известном факторе.

## FIT-only search, контроли, данные

`collision_hash_design.py`: две цели без supervision:
- support pressure: FIT E[(a_i b_j)²], нормированная product mass + 15% uniform floor, penalize same-bucket co-mass и глобальную occupancy;
- covariance: FIT relative squared Gram distortion к explicit outer + .08 weighted pressure + .02 global pressure. По каждой паре 2 restart ×192 greedy moves; знаки/перестановки/новые слоты. Без CAL/HELD в optimizer API; role-injective вариант строго не позволяет повтор hash внутри роли. Результат immutable; CAL используется только для выбора статических random/balanced вариантов среди четырёх seed (unlabeled kernel distortion). Не используются правильные ответы, output tokens, классы или retrieval target labels. Выбор зафиксирован до held.

Сильные контроли при **одинаковой суммарной выходной ёмкости**: CAL-selected random4, mixed-radix balanced4, multi2/multi4 с независимыми sketches и 1/√n scale, dense scaled orthogonal matrix, FIT PCA projection и FIT top-coordinate flat projection. Второй этап добавляет CAL-selected injective random4 / injective stride-balanced4 и два constrained support/covariance. Orthogonal/PCA и multi-sketch расходуют больше материальных ресурсов, отражено ниже. Не объявляем равным storage только потому, что output width одинаков.

Три домена, exact source geometry:
1. Actual архивный C 64D: FIT owner12149, CAL13411, initial HELD12157/13417 (actual h bytes/archived SHA). Role recombination из наблюдавшихся blocks — detached novel compositional probe, не реальная новая физическая реплика. FIT/CAL/HELD owners различны.
2. Actual `KnowledgeBody` external typed witness capture: FIT14071, CAL14073, initial HELD14079/14083; фактические paired public forward/reverse observations, `pack_field`, 16 facets ×4 coordinates. Synthetic declared external observations; не semantic learning.
3. Controlled structured sparse roles: FIT14101/CAL14103, stationary HELD14107/14109, adversarial complementary-support shift14111/14113. Новый source owner, не target feedback.

Первый этап: 96 unlabeled FIT compositions, 96 CAL, 96 gallery compositions на held owner, per role local clusters, noise .03/.12/.30. Initial C12157 explicit outer имеет всего 35/96 отличимых gallery products (дубликаты значений ролей, несмотря на разные source index tuples); baseline exact retrieval35/96. В остальных панелях retrieval .30 часто насыщено, поэтому один высокий score не свидетельство лучшей геометрии. Эти данные сохранены и **не** пересчитаны после refinement для заявления независимого результата.

После локализации ранга — новая структурная инъективная гипотеза, тот же FIT/CAL, не повторно выбирались по initial HELD. Независимая квалификация на восьми новых collision-test owners:
- actual C13843/13853: реконструированы только archived observed frames из ранее нативных source receipts. Exact source pin, **198/198 observed frame matches на каждый owner**, 18 уникальных source h в каждом, native clocks unchanged. Не повторялось обучение; 0 новых тиков. Unique role banks (3,6,3) и (2,6,3); **54+36** distinct exact gallery compositions, исчерпаны все unique combinations.
- fresh typed HKB external owners14087/14089: unique gallery96+96, actual typed factual pins, source owner независим.
- fresh stationary synthetic14119/14121 (96+96) и shifted14123/14129 (96+96).

Второй этап 666 distinct gallery items на budget, все уникальны по explicit outer; не считаем два budget независимыми observations. Чистая геометрия, две near-boundary смеси .55/.45 и .60/.40 изменённой одной роли с самым близким one-role distractor из exact gallery, small noise .03; отдельно повышенный role-scaled noise .6/1.0/1.5. Цель используется только **в оценке**: сравнить ranking/nearest reference exact outer, включая pairwise sign и agreement. Никаких retrieval target при hash learning.

## Главная находка: известная роль, сохранённый rank

Independent confirmation, 768 known-factor SVD panels на выбранную стратегию (8 owners ×2 widths ×48 panels; 8 anchors на каждую сторону каждой пары; zero fixed factor исключался по заранее определённому правилу):

| Метод | Rank-deficient / 768 | Numeric model payload bytes |
|---|---:|---:|
| CAL-selected standard random | 608 | 1176 |
| CAL-selected mixed-radix balanced | 320 | 1176 |
| FIT support, unconstrained | 352 | 1176 |
| FIT covariance, unconstrained | 304 | 1176 |
| Multi2 | 16 | 2328 |
| Multi4 | 0 | 4632 |
| Dense orthogonal | 0 | 983064/1966104 |
| FIT PCA | 136 | 983064/1966104 |
| FIT flat top coordinates | 720 | 1048/2072 |
| **Injective random / stride-balanced** | **0 / 0** | **1176** |
| **Injective support / covariance** | **0 / 0** | **1176** |

Все 10 injective variants, включая CAL-невыбранные случайные, **7680/7680** полных ранг-панелей. Это повторение ограниченного измерительного пространства, не универсальная теорема (см. adversarial rank15/16 выше). Multi2/Multi4 и dense orthogonal также мощны, но за дополнительную работу/память. Например new actual C256, finite known-factor conditional p95 mean ≈3.58 для injective-balanced и4.02 covariance-injective vs6.84 multi4; не сравниваем finite condition для стратегии с повсеместной потерей ранга без отдельного rank-def count.

Initial arithmetic audit на всех кандидатах: 73 728/73 728 raw hash-row results побитово совпали с независимым **explicit outer scatter**. Confirmation 79 920/79 920; итого 153 648 exact arithmetic checks (не independent samples, multi-sketch даёт дополнительные components). Никаких FFT approximations для этого proof. Не означает, что output sketch тождественен огромному исходному outer vector, только его заданной signed projection.

## Независимая геометрическая проверка (mean held relative Gram Frobenius error, меньше лучше)

| Domain / total width | Random | Mixed-radix | Injective balanced | Injective support | Injective covariance | Dense orthogonal |
|---|---:|---:|---:|---:|---:|---:|
| Actual C 256 | .375 | .650 | .267 | .266 | **.247** | .271 |
| Actual C 512 | .229 | .370 | .191 | .177 | .169 | **.163** |
| Typed HKB 256 | .296 | .367 | .218 | .223 | **.187** | .255 |
| Typed HKB 512 | .173 | .289 | .158 | .150 | **.129** | .141 |
| Structured stationary 256 | .312 | .550 | .292 | .245 | .239 | .302 |
| Structured stationary 512 | .250 | .360 | .187 | **.097** | .134 | .203 |
| Support shift 256 | .392 | .637 | .302 | .301 | .338 | .335 |
| Support shift 512 | .242 | .390 | **.183** | .194 | .239 | .220 |

На stationary synthetic структуре FIT top-coordinate flat иногда намного лучше Gram (.030 на512), но на абсолютно новом support его kernel error=1.0 (все знания проецируются в ноль), retrieval 2/192 на noise1.5. PCA тоже сильно overfit known supports: shift .959/.748. Поэтому нельзя выбрать оптимизированную по old FIT geometry модель как универсальную. Простая injectivity улучшает actual C и typed без ранговой потери; FIT covariance приносит дополнительные actual gains, но на shifted support ухудшается относительно static injective-balanced. На 256 shifted injective random также сильный .291, поэтому не выбирать постфактум лучшую из held-результатов.

Collision pressure не равен rank и не полностью определяет kernel distortion. Actual C256 mean held weighted collision pressure random .996, mixed-radix1.109, injective-balanced .759, covariance-injective .780; на512 соответственно1.011/.888/.632/.635. Global colliding product pairs mixed-radix меньше, но роль хуже; FIT covariance может улучшить Gram, не уменьшая каждую метрику. Остальные occupancy, distortion, false-near, nearest-neighbor and rank-condition receipts сохранены.

### Retrieval under noise: полезный, но не универсальный эффект

| Domain / width | Random | Injective random | Injective balanced | Injective support | Injective covariance | Orthogonal |
|---|---:|---:|---:|---:|---:|---:|
| Actual C 256, noise1.5 exact-outer agreement /90 | 62 | 72 | 71 | 72 | 65 | 70 |
| Actual C 512 /90 | 77 | 73 | 77 | 84 | 75 | 83 |
| Typed HKB 256 /192 | 122 | 142 | 127 | 133 | 136 | 140 |
| Typed HKB 512 /192 | 150 | 157 | 161 | 154 | 162 | 153 |
| Shift 512 /192 | 154 | 163 | 165 | 159 | 163 | 166 |

Near-boundary mix .55/.45 pairwise sign agreement: actual C90/90 у всех injective и многих strong controls; typed256 random181/192, injective-balanced188/192 и covariance-injective188/192, orthogonal184/192; typed512 random184/192, injective-balanced187/192, support-injective189/192, covariance-injective187/192, orthogonal190/192. Гипотеза **избавления от гарантированной потери ролевого rank** подтверждена на этих панелях; улучшение свободного выражения знания или всех rankings нет. Fit-covariance не доминирует над простой injective-geometry по шумовому retrieval. No native language outputs in this research.

## Защита уже приобретённой геометрии

На каждом domain и budget старые 192 admitted frames (FIT+CAL). Static old model bitwise 192/192; независимый naive refit support на новых observations тем же начальным seed **0/192** старых outputs неизменных в каждом условии. Новый model pin отдельно, никогда не подменяет old generation. Это не обучение нового владельца и не уничтожение старой памяти, а измеренная опасность rehash.

`ReserveGeneration` фиксирует уменьшенный base (224/448) + reserved32/64 coordinates **внутри** total output256/512. Immutable base hashes, exact admitted support union across ALL old product coordinates. Добавить координату допустимо только если она была **точно нулевая во всех admitted frames**, но ненулевая в новом независимом observed data; выбирается по новой product energy без labels. Перемещаем такой продукт из старого hashed bucket contribution в отдельный exact reserved slot (не дублируем). Prefix старых reserve assignments не меняется. Field admission union монотонный, новые slots → new generation serial; при отсутствии безопасных slots явный refusal, old geometry не меняется. Гарантия только наблюдавшихся admitted frames, не всех гипотетических перефразировок.

- Actual dense C: old union covers all product coords (0 safe); typed HKB со многими sparse samples тоже покрывает всё (0 safe); корректный refusal0/32 и0/64. Для C использованы новые recombinations прежнего FIT owner только как refusal diagnostic, не held data, не claim independent B generalization. Typed B owner14085 независим.
- Structured shifted B owner14117 независим: заполнены32/32 и64/64 slots, **192/192 старых представлений побитово**, все 192 stationary held outputs также unchanged в данном support-controlled fixture. New shifted held Gram256 .4663→.4069 и .4907→.4282;512 .4169→.3048 и .4257→.3293. Это улучшение относительно **того же зарезервированного base**, не превосходство над сильным full-width injective learner. Retrieval на easy panel уже насыщено. Old output bytes 192/192 во всех шести domain×width условиях; эти comparisons разделяют old data по width, не independent subjects.
- Reserve numerical storage 2520B (1176 base +1344 support booleans) →2648/2776B со всеми новых indices; fixed output budget. При refusal 2520B no changed geometry. This is serialized numeric payload, not Python RSS. Actual support union must be accounted; никакого бесплатного бесконечного роста.

## Compute и рекомендация

Single hash storage 1176B независимо от output width; per-source ideal direct active pair products Σnnz(role_i×role_j), никакой дополнительной математики при смене назначения hashes, multi2/multi4 повторяют ту же активную работу 2/4 раза. В этом эксперименте bulk reference сначала явно формирует **1344** product coordinates/frame (три блока576+384+384); ledger отдельно содержит bulk_outer_products, bulk_scatter_terms, ideal_direct_active_pairs, dense_macs, coordinate_gather_terms. Не выдаём bulk Python время за production kernel. Dense orthogonal payload ≈836×/1672× single sketch, MAC per frame122880/245760; strong high-memory comparator. FIT search support-injective ~23.5–24.8ms, covariance-injective ~140–164ms на модель из трёх пар (CPU1, фиксированный 2×192 search), только offline registration; ordinary unconstrained support15–21ms, covariance131–155ms. No hardware throughput/energy claim.

**Предложение для Blue:** для новой generation перепрофилировать signed hash assignment на typed role-injective, с global balanced stride как простым, дешёвым обязательным control. FIT covariance optional candidate, подтверждать на независимых owner и проверять rank/conditioning, not just bucket count. Сильные random-injective и balanced-injective baseline сохранять; не пересчитывать существующие HKB traces под старым generation, даже если новая геометрия заметно лучше. Это кандидат на последующее independent native integration, не готовое нативное обучение. Reserve relocation только там, где actual old-support zero guarantee даёт честный безопасный append; у dense C и фактического typed мира в этом тесте он запрещён.

## Артефакты

`collision_hash_design.py`, `test_collision_hash_design.py` (8 tests PASS), `benchmark_collision_hash_design.py`, `benchmark_collision_hash_injective.py`; raw initial and independent confirmation `.json.xz` по трём domain, summaries по domain, SHA evidence index и exact logical summary manifest. Raw source h, model hash assignments, optimizer receipts, FIT/CAL scores, held rankings/known-factor singular summaries, archive SHA и reserve proofs сохранены. Большие monolith summaries локальны; per-domain parts ≤600KiB. HMT14/actual HKB source extraction verified, CPU1, **0 новых нативных тиков**, GPU не применялся, core/main не редактировались.
