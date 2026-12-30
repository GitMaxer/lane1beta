# V21 — adaptive property-bridge lifecycle: contextual → null → global

**Статус:** реализован и проверен отдельный экспериментальный CPU-компонент. 0 native owner, 0 native W/CA3/SLL updates, `execution_permitted=false`, `release_permitted=false`. Это контролируемое доказательство работы политики жизненного цикла property-моста, не доказательство нативного обучения, знания, свободной генерации или уменьшения энергии.

## Мотивация и механизм

Даже правильно различённые пространства не гарантируют, что связь между ними остаётся верной при смене среды. В качестве концептуальной мотивации: [Xu et al., Adaptive Synaptic Scaling in Spiking Networks, TNNLS, DOI 10.1109/TNNLS.2024.3373599](https://ieeexplore.ieee.org/document/10479209/) рассматривают зависимое от истории входа регулирование силы синапса и селективность; [Han et al., Similarity-based context aware continual learning for SNNs, Neural Networks, DOI 10.1016/j.neunet.2024.107037](https://pubmed.ncbi.nlm.nih.gov/39708703/) исследуют контекстно-зависимое повторное использование/расширение нейронов. Это другие механизмы обучения и другие задачи; их результаты не переносятся на наш организм. V21 использует более узкую проверяемую гипотезу: локальный мост должен получать право на действие только от свежих, независимых наблюдений свойств и может потерять это право без разрушения несвязанной карты.

`bridge_lifecycle_v21.py` оставляет V7 estimator и `crossed_v7` grammar неизменными. В каждом окне извлекаются строго фактические literal spans mass/kind/texture/context. Семейства `mass↔kind` и `mass↔texture` обучаются независимо. Role, query, teacher, native scores, скрытый token и native identity anchor не являются признаками estimator; ref исключительно разделяет семейства и уравновешивает веса наблюдений, либо выбирает blind-control bucket. Ролевые/Query повторы не повышают число голосов; повтор с иным несвязанным property также dedup-ится внутри своего собственного измерения.

- Каждый FIT/CAL/held group заранее закреплён в immutable registry; по две независимые пары ref на каждый split и каждое окно. Свежий raw source SHA, canonical ID, точная revision=0, согласованное literal имя ref, уникальность и assigned group проверяются до допуска. Повтор, изменённая revision, чужой ref, held retag, новая CAL label-schema, недостающая независимая группа или замена registry отклоняют **всё** окно. Не поддерживается молчаливое исправление прежних записей: новой ревизии нужен новый prospectively designed ledger. Все map payload хранятся immutable bytes.
- V7 ridge fit только FIT, критерии на CAL: normalized error ≤0.8, minimum relative gain ≥0.08 относительно declared comparators, FIT error также ниже comparators. Local сравнивается с shared, matched-support shared, wrong context route, equal-total blind bank. Shared проверяется против FIT constant. Кандидат допускается после двух последовательных независимых окон с одинаковым qualified route **и** дополнительной проверки pooled FIT map на обоих отдельных CAL. CAL не входит в fit. Контекст не является целевым токеном; это буквально наблюдаемый параметр источника.
- Incumbent на каждом свежем CAL проверяется против честных текущих FIT controls. Удержание не требует замены map, если текущая карта хорошо проходит. Слабый всё ещё положительный gain при ошибке в пределах допуска, но ниже strict margin, переводит карту в `WEAKENED` (diagnostic strength .5). При существенном отказе `SUSPENDED` (strength 0, карта временно выделена, не используется). Два последовательных CAL отказа `DROPPED` (освобождение active slots, старые exact accepted map + decisions хранятся в ограниченном archive, не выбираются адаптивным read). Новый route должен снова квалифицироваться на двух окнах. Фиксированный контроль навсегда сохраняет первую принятую карту; blind bank получает две карты без contextual routing, rolling 2-window FIT. Это matched максимум capacity, не утверждение равного числа фактически заполненных слотов или вычислительного/физического бюджета.

## Контролируемый CPU результат

6 окон `contextual×2 → linear_null×2 → global×2`, 72 непересекающихся ref (36 пар), 384 FIT/CAL raw sources и 192 held raw sources. 64 admitted raw/окно; после dedup по источнику свойства 64 уникальных participant measurements/window. 32 held observations на направление/окно из wholly reserved unseen ref, никогда не поступавших в fit. Null является ортогональностью линейной связи, не полной статистической независимостью. При этом независимое семейство mass↔texture имеет постоянный global закон во всех 6 окнах. Никаких teacher/response IDs в панели не существует.

| Окно | kind A→B / B→A | texture A→B / B→A |
|--|--|--|
| 0 contextual | PENDING | PENDING |
| 1 contextual | ACTIVE local | ACTIVE shared |
| 2 null | SUSPENDED | ACTIVE shared |
| 3 null | DROPPED | ACTIVE shared |
| 4 global | DROPPED, shared pending | ACTIVE shared |
| 5 global | ACTIVE shared | ACTIVE shared |

**Две несвязанные texture карты сохранили те же точные SHA во всех окнах 1–5,** без переписывания под изменение kind law. Старые local kind maps сохранены в archive, но не используются после drop. Адаптивный kind получает новый shared map на окне5, не переносит неверный местный закон. Это положительный результат механизма локального распределения и удаления мостов; не evidence о сохранении ранее выученных ответов SNN.

Held normalized MSE (нормировка текущим FIT target variance; меньше лучше):

| Window/law | Adaptive A→B / B→A | Fixed frozen | Blind bank | Покрытие adaptive |
|--|--|--|--|--|
| 1 contextual | .26531 / .20118 | .26531 / .20118 | 1.00634 / 1.02360 | 32/32 |
| 2 null | 1.00000 / 1.00000 | 1.40816 / 1.73964 | 1.00000 / 1.00000 | 0/32 |
| 3 null | 1.00000 / 1.00000 | 1.40816 / 1.73964 | 1.00683 / 1.03335 | 0/32 |
| 4 global, first window | 1.00000 / 1.00000 | 1.40816 / 1.73964 | .54997 / .45963 | 0/32 |
| 5 global | .26531 / .20118 | 1.40816 / 1.73964 | .27515 / .20353 | 32/32 |

Важно: при нулевом покрытии 1.0 означает **FIT constant fallback только в метрике**, не выученную адаптивную связь; сам мост abstains. На первом окне нового закона адаптивная политика запаздывает и проигрывает blind, цена двухоконного доверия. В глобальном режиме разница с текущим blind мала; нет основания утверждать универсальный выигрыш. Стабильный texture .26531/.20118 в окнах1–5, при этом blind иногда немного лучше (например A→B .26462 на окне5). Learned identity authority у всех held false, а возвращённый native64 остаётся побитово исходным.

### Отдельная проверка weakening boundary (exploratory)

Отдельный маленький controlled stress: на двух первых contextual окнах принят local map, в третьем FIT contextual, а в 8 фактических raw CAL источниках изменены только наблюдаемые kind literals (фиксированный mask из предварительного detached поиска, поэтому это **не независимый confirmatory** тест). Не использован ни один held source. На Dawn B→A old map normalized CAL error .7781065, gains shared .2218935, matched shared .07843588 (<.08, >0), wrong route .7119387, equal-total blind .3469575. Реальный source-only CAL gate перевёл incumbent в `WEAKENED=.5`, не выдал full eligibility; противоположное направление и unrelated texture остались ACTIVE. Exact raw source receipts и отдельный snapshot сохранены; 192 admitted FIT/CAL observations в этом stress, повторяет начальную controlled историю и не считается независимой репликацией.

## Capacity, receipts, reproducibility

Общее ограничение каждого из трёх policies: 8 возможных map slots / 28 FP64 coefficients (224 B **numeric payload only**). У adaptive peak 6 maps/21 coefficients, включая временно suspended, после drop 2 maps/7 coefficients, final 4 maps/14 coefficients. Fixed остаётся21, blind использует28 при диагностике. Исторический archive 6 accepted bundles/28 coefficients/224B payload, общий лимит24 bundles. Source provenance, maps, snapshots и decision receipts намного объёмнее: архив full JSON 786292 B, gzip168558 B. Не выдаём уменьшение числовых коэффициентов за физическую память/энергию SNN. Однопоточное detached CPU повторение: ~1.51 s wall, peak child RSS 34476 KiB; exact summary/gzip repeat, не native tick/energy measurement.

`audit_bridge_lifecycle_v21.py` воспроизводит все решения, карты и held metrics **из записанных raw source bytes**, не вызывает panel generator; проверены обе snapshot SHA и весь архив. Main snapshot `fac0b949c3ee9a36de552dadf678ba4acbd8c3245aa96f9b2372b67c5092c32e`, weak snapshot `0cba88a998830b218f4cd38b972ec8f250cf100ee73b625448e89e7d297592fe`, gzip `5fcf05ddf12bb67f021139c33b8ade83081c0b133d9a96e9038bf828888f1aa8`, raw `523536be9687425cd94da11c6226c9b898398f7adb665773ca807a7a6d10e140`. Tests 8/8 (atomic source refusal, FIT-only coefficients provenance, frozen registry, weak/suspend/drop/reactivate, identity passthrough, capacity, dedup/immutability).

Actual G13d raw 3663 SHA743179a785a232748b9368ccb2df44e452a4f18c2588e2c4f5973f200f86768e содержит один source-only inventory 12 событий, не квалифицированные независимые repeated property FIT/CAL drift windows. Не подгоняем данный материал под V21, нет actual native V21 gain. Следующий реальный эксперимент должен заранее построить независимые source-only observations с физическими typed receipts, доказать causal native acquisition vs stock/physical/dose controls и одновременно удержание конкретных ранее выученных ответов; текущий модуль кандидат для detached оценки, не автоматический native writer.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python run_bridge_lifecycle_v21.py --out /tmp/v21.json --full /tmp/v21.json.gz
python audit_bridge_lifecycle_v21.py --full v21_lifecycle_receipts.json.gz --summary v21_lifecycle_result.json --out /tmp/v21-replay.json
python -m unittest -v test_bridge_lifecycle_v21.py
sha256sum -c V21_LIFECYCLE_SHA256SUMS
```
