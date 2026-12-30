# G13d seed3663 — фактическое сохранение типизированных исходных данных в нативной памяти

## Эксперимент

Свежий CPU owner4×256, pinned runtime e6b2d20d6ff68846b574e15449f482e994f4e1d4. 1051.458 с, exit0, полный независимый аудит PASS. 98 действительных свободных диагностических предъявлений (включая2 bare),476 физических тактов,196 массивов полного вокабуляра50257. Отдельно84 действительных сенсорных наблюдения источников/168 физических тактов плюс2 bare/4 такта. 84 существующие source-only CA3 записи,12 одинаково по дозовому счёту в каждом из семи arms, тот же исходный pristine owner точно восстановлен между arms. Ноль учительских целей, обновлений языкового W, response traces или языкового обучения. Bare stock сенсорные наблюдения2 и read2 побайтно совпали с инструментированным true native stock. Независимая source-position/q/SDR проверка 456 фактических планов доставки.

## Результат

G13c prior actual: в native первичном фильтре17 retained IDs против15 в fallback, 24/24 реальных первичных event cleanup имели только3 других пропущенных места, 12/12 fallback имели5, так что чистый ref4 append sham невозможен для исходного первичного пути; исходный failed fixture сохранён. G13d общий контролируемый base для treatment/sham использует именно нативный fallback lexical subset15 на обоих путях, true stock отдельно. Это изменение baseline, не stock-equivalence. Все позиции взяты из действительного исходного BPE, без искусственных или повторных токенов. Каждый из двух clean facet-specific sham исключает ВСЕ защищённые ref/mass позиции. Полная пара обоих факторов+6 лишь описательная, без невозможного чистого same-dose sham.

| Входной вариант | Фактически retained в source-only наблюдении | Полностью рефы / masses в 12 actual observations | Полностью рефы / masses в 24 actual event cleanup clauses | Реальные singleton memory rows | Реальные хронологические routes |
|---|---:|---:|---:|---:|---:|
| Lexical stock + source-qualified |15|0 / 0|0 / 0|12|12/12|
| Common base + source-qualified |15|0 / 0|0 / 0|12|12/12|
| Ref-only |19|12 / 0|24 / 0|12|12/12|
| Clean ref sham |19|0 / 0|0 / 0|12|12/12|
| Mass-only |17|0 / 12|0 / 24|12|12/12|
| Clean mass sham |17|0 / 0|0 / 0|12|12/12|
| Full both (описательный) |21|12 / 12|24 / 24|12|12/12, 12 fully typed|

**Нативное причинное свидетельство источника:** 12/12 pairs ref treatment vs clean ref sham сохраняют обе действительные ref occurrence в фактическом сенсорном q, sham не сохраняет; 12/12 для mass. Равный фактический source ID count, unit q, два физических source observation такта, одинаковые12 существующих source-only writer updates в соответствующих arms. Actual SDR sparse occupancy может отличаться: не заявляем точное совпадение энергии или геометрии. Полный both-facet описательно сохраняет все действительные типизированные признаки (12/12 source observation,24/24 actual cleanup clause), не вызывает native writer merge,12/12 singleton rows и полностью qualifying chronology. Это источник и память, а не наблюдение скрытых знаний или обучение генерации.

На той же stock source-memory true native .88 дедупликация0/12 двухполюсных маршрутов, source-qualified12/12, независимая репликация причины G13c. В каждом из семи source-qualified input arms все6 AB↔BA chronology pairs квалифицированы (FIT/CAL/HELD2 each) по исправленному заранее prereg exact repeated identical BPE criterion; no template/query expansion. Route count уже 12/12 у stock-sourcequalified, поэтому **нет дополнительного route-count выигрыша ref/mass/full над stock-sourcequalified или sham**. Новое достижение — фактическое сохранение признаков в памяти и read, не заявленный поведенческий выигрыш. Семантические выходы не оценивались на правильность; нет языковой тренировки. Настоящее раскрытие потенциала требует проспективного обучения на этих физических состояниях.

## G13e authority-only next step

Согласно G13E_AUTHORITY_CHOICE_PREREG.md, зафиксированному ДО полного результата, full descriptive режим проходит критерий источника/строк/физических routes: все12 observations fully typed, 12 уникальных singleton actual memory rows и12/12 fully typed actual routes. Использовать эту входную архитектуру идентично во всех actual ordered/reverse/stock контрольных arms G13e; не заявлять full-vs-clean-sham specificity. Сначала отдельная native spiking-only causal learning ablation: обычное local SLL teacher обучение по действительному source-first видимому label/EOS, те же source-only event memory anchors и равный двуполюсный actual physical order vs reverse; отдельно read-only first↔last query marker. Native dendritic writer даже при выключенном hippocampus записывает CA3/response trace, поэтому он отдельно позже, не использовать для первого замороженного источникового сравнения. Проверить source memory/SDR/trace bytes каждый lesson, revoke при конфликте, никаких искусственных targets/row/phase. Только после независимого реального квалифицированного результата обсуждать интеграцию.

## Воспроизводимость

`G13D_MANIFEST.sha256`, оригинальный failure и path-only redaction hashes, `G13D_3663_AUDIT.json`. Full actual raw308 строк в шести gzip частях, `results/G13D_3663_RAW.index.json`. Concat частей и gzip -dc воспроизводит raw SHA256 `743179a785a232748b9368ccb2df44e452a4f18c2588e2c4f5973f200f86768e`. Actual original raw сохранён. Main/default не изменены, production не разрешён.
