# V627 — новые факты, порядок уроков и динамические margin-ограничения

**Итог:** преимущество U→A/B перенеслось на шесть новых идентичностей и оба заранее выбранных независимых seed: **24/24 старых и 10/36 новых** против 19/24 и 5/36 у A/B→U. Dynamic guard помогает в одном порядке и ухудшает другой, поэтому не допускается по умолчанию. Дополнительно обнаружен отдельный ранний барьер: seed 6273 утратил все старые ответы **после записи новых фактов без изменения W**, из-за отсутствия физических событий.

## 1. Протокол с независимыми seed и новым набором источников

Сначала 6271 и 6273 (оба прошли исходный A-gate 12/12 без подбора по B или U; запасные seed не понадобились). Новые B: Mg/12, Al/13, S/16, Ni/28, Zn/30, Sn/50 по [официальной таблице IUPAC](https://iupac.org/what-we-do/periodic-table-of-elements/), новые identity/prompt variants, не предыдущие шесть B. Это новый набор фактов в том же домене, не независимый научный домен. До записи B оба 0/18. Реальная hippocampus-only запись шести фактов: 54 физических тика на seed и W байтово неизменна. A начально приобретён V609 training-only bounded fit; B обучается только нативными scored updates, без глобальной подгонки. В U заменены ambiguous пары, неизвестные identities не пересекаются с новым B. Полный native vocabulary 50 257, 12 A,18 B,12 U heldout.

Общий B4 owner после четырёх B waves; пять веток восстанавливаются из точного одного snapshot на seed. 22 actual visits и 87 scored updates у каждой финальной ветки: AB→U, U→AB, чередование U/AB по два урока, AB→U с guard, U→AB с guard. Это одинаковый инвентарь и учительская экспозиция, не гарантированное равенство физических тиков. Исходная норма каждого столбца фиксирована 1.25 anchor norm, unchanged waterfill V625. Static wide protection использует только действительно eventful traces, число рядов не подгоняли по heldout. Dynamic capture после B4 только для старых **training-типа** запросов; все ветки, включая неguarded, стартуют с одной post-capture копии, без нового изменения W или source memory.

## 2. Динамическая защита: модель и реализация

Пусть X — old physical feature matrix после записи B, d=(I−QQᵀ)x — свободное направление для нового actual read. Дополнительно фиксируем реальные training traces Z после B4 (26 на каждом seed; 14 CONTINUE,12 STOP). Для CONTINUE y!=EOS: две независимые границы
```
m_content = s_y − max_{j ∉ {y,EOS}} s_j
m_role = s_y − s_EOS
```
Для STOP y=EOS: m_role=s_EOS−max_content. Floor для каждой строки min(initial margin,0.1); ошибочный начальный margin не выдаётся за правильный навык и не обязан стать положительным. При направленной записи в один столбец c:
```
margin(t) = margin(0) + sigma * (Z_i · d_signed) * t
t <= slack / (-slope)  when slope < 0
```
Дополнительные caps входят в оптимизацию waterfill до allocation, затем фактический column write перепроверяется на обновлённом score cache. Защита применяется только в native teacher updates. Быстрый ремонт кэша одного столбца, полный пересчёт в конце. Последовательные ограничения консервативны и могут препятствовать координированным обновлениям. No inference filter, no forced EOS, no external answer routing. Static X exact protected raw scores и исходный norm cap сохраняются.

## 3. Новый обнаруженный барьер до локального обучения B

| Seed | A до B storage | A после B storage, W неизменна | Actual eventful старые content /28 | Actual eventful STOP /24 | Ранг X после записи |
|---|---:|---:|---:|---:|---:|
| 6271 | 12 | 12 | 28 | 24 | 52 |
| 6273 | 12 | **0** | **0** | **3** | 3 |

На 6273 все 12 неправильных A после хранения — **eventless empty**, не eventful learned EOS. 49/52 teacher positions без событий. Это подлинный native non-W сбой, а не следствие изменения проектора или недостатка пространства W. Сохранили проблемный seed: не подменяли защиту отсутствующих рядов и не отбрасывали плохой результат. После B4 старые ответы восстановились 12/12 на обоих, с 26/26 eventful dynamic rows. Таким образом, статический span двух seed оказался неодинаковым именно вследствие физической доступности. Между seeds не утверждается matched span; сравнение методов честно парное внутри каждого owner.

## 4. Реальные нативные результаты

| Seed | B4 A/B/U | A/B→U | U→A/B | Interleave 2 | A/B→U guard | U→A/B guard |
|---|---|---|---|---|---|---|
| 6271 | 12/2/0 | 11/5/0 | **12/5/0** | 12/6/0 | 11/5/0 | 12/5/0 |
| 6273 | 12/5/0 | 8/0/0 | **12/5/0** | 12/0/0 | 10/3/0 | 8/4/0 |
| **Итого /24,/36,/24** | 24/7/0 | 19/5/0 | **24/10/0** | 24/6/0 | 21/8/0 | 20/9/0 |

U→AB воспроизводит выигрыш по A и B на новом наборе фактов и независимых seed, включая eventless stress seed. Это на 5 старых и 5 новых полных ответов лучше относительно AB→U (B 10 против 5 при одинаковом числе visits и actual scored updates). У обоих seed U→AB по старым лучше; по B на первом не ниже, на втором существенно лучше. Interleave лучше на 6271 по B (6/18), но на 6273 теряет все ранее освоенные B, поэтому не универсальная замена. Явное U 0/24 во всех ветвях; неправильные ответы и eventful immediate EOS не отказ.

Dynamic guard на 6271 **не связывает** обновления: 0 caps tightened, 0 dynamic writes limited; final W hashes и все результаты свободной генерации соответствующих guarded/unguarded ветвей точно одинаковы. На 6273, где X имеет только 3 STOP rows:
- AB→U guard улучшает 8→10 A и 0→3 B; 14 плановых caps constrained и 41 actual writes bounded.
- U→AB guard ухудшает 12→8 A и 5→4 B; 33 плановых caps constrained и 39 actual writes bounded.
- Финальные dynamic role/content floors на обеих guard ветвях удовлетворены в пределах 2e-6 (max observed dynamic shortfall 1.195e-8 и max cache errors <5e-15). Это finite trace guarantee, **не гарантия удержания на heldout**. Более жёсткая защита может быть вредной при другом порядке, поэтому не включать автоматически.

## 5. Сертификаты, объём и интеграция

504 heldout generations (2 seed × 6 checkpoints ×42; не включая подготовительные проверки), 3 650 физических replay ticks, 979 scored updates, 2 366 actual changed-column slots; B4 посчитан один раз/seed. 6 физических архивов проверены по bytes/feature/label/source-W и actual per-event receipts: A_pre 26×516 оба, source-wide 52×516 и 3×516, dynamic B4 26×516 оба. Max drift исходной exact table ≤1.686e−7. Подтверждено точное равенство всех weights вне actually authorized teacher/rival writes, неизменная native source memory и точный возврат owner B4/initial. `verify_results.py` строит `AGGREGATE.json` из сырых данных, включая source-collapse и динамические фактические caps.

317 selected tests + 7 subtests passed, 1 warning на detached **main 7a30b5f**, CRITICALITY source gate `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. Native replay panels исполнялись на research runtime, не перепрогнаны на изменённой criticality main. Production не изменён. При финальной сверке main независимо продвинулся до **d8bce5d**, добавив detached fixed-anchor stage localization / reject-only admission reference и тесты, без изменений production source. Повторно на exact detached main d8bce5d + research overlay: **344 passed + 11 subtests**, тот же CRITICALITY source gate. Новый main reference явно отделяет temporal bracketing от causal isolation и требует нативного адаптера с verified physical credit и точными checkpoints; применим к планируемому V628, но не выдаётся за реализованный native causal recovery. Main не изменяли, пуш только research branch. Не полный native suite, не G3, GPU или measured energy. [Научная основа, ограничения и predeclared protocol](RESEARCH_NOTES.md).

## 6. Следующее наиболее перспективное направление V628

**Native eventful recovery после записи источников, до пластичности.** Сбой 6273 (A 12→0 и физические traces 52→3 при точном W) — upstream барьер, который cannot be fixed by more projector constraints. На новом источнике измерить безопасные read-only физические recovery windows/settling и восстановление отдельных non-W checkpoints при неизменных W и source memory, последовательно проверить роль химии/рецептивной активности/phase preparation с exact rollback. Сравнить отсутствие дополнительного recovery, matched physical recovery и native replay; никаких подставных events, ответов или decoder bypass. Проверить восстановление old eventful outputs и реальных traces до пластического учителя, затем B4 и preferred U→AB в независимых seed. Отдельно измерить role-only vs content-only dynamic constraints на тех же actual B4 traces, чтобы избегать защиты nonbinding/вредных caps. Явный отказ остаётся отдельной научной задачей; order candidate ещё не production.
