# P134 — устойчивые append-only страницы и запас различимости

P133 binary hash split пересобирал все старые страницы,
на 256D терял часть старых ответов. Новый Stable layout
никогда не перекладывает квалифицированный адрес в
другую страницу при unrelated acquisition. Старые
page ID и numeric payload сохранены; новые cells
поступают в новые страницы (максимум 8). Отзыв не
переиспользует logical cell. Второй режим заранее
резервирует margin (.75D score, .5D gap) при допуске
новой страницы: если не хватает, делит только
provisional страницу. Read по прежним порогам и
среди всего глобального sense vocabulary. Никакой
подстановки exact truth.

4 actual Flat CPU seed: два P133 controlled (10493/10499)
и два свежих (10501/10507), 8→24→48 lexical ×3 domain,
0 физических тиков. 144 distinct keys /576 held source
clauses на финальном cohort каждого seed, все source-aware
roles квалифицированы. Authored opaque sense labels.

| Финал, 4 seed /576 distinct keys | Correct | Old 72-key retention | Page count /seed |
|---|---:|---|---|
| 256 fixed append | 551/576 | 68/72,68/69,68/69,68/68 | 18 |
| 256 margin reserve | **576/576** | **72/72 ×4** | 38,43,42,42 |
| 512 fixed append | **576/576** | **72/72 ×4** | **18** |
| 512 margin reserve | **576/576** | **72/72 ×4** | 25,26,23,27 |

Naive P133 hash 27 pages final per seed, все предыдущие
пересобирались. Здесь **100% старых page pins** сохранены
на обоих unrelated этапах роста у всех режимов.
На 512 fixed conflict local 143/143 elsewhere protected
и 144/144 восстановление; аналогично reserve,
у 256 fixed в одном seed конфликт изменил ещё один
ранее пограничный numerical outcome. Reserve все 4 seed
сохранил защищённые 143/143 и restored144/144 обеих width.
1/1 unit test (stable layout, exact old pins, conflict, foreign plan).

**Решение по prereg:** 512 reserve 4/4, 256 reserve 0/4
по memory constraint (хоть accuracy/retention полные).
При этом более простой 512 fixed тоже 4/4,
**18×2 048=36 864 B**, против 55 296 B hash и
47 104–55 296 B reserve, экономия 33.3% по сигналу
относительно hash с exact old retention. Предпочтителен
fixed512 на этой выборке; держать reserve как
явную политику для constrained instantaneous width
256, но признавать цену 38–43 pages. Оба режима
не доказывают превосходство над flat и не должны
автоматически менять real runtime. Проверить другой
размер набора/реальные polysemy и обновления без
переобучения общего Θ.
