# BLUE — Causal Temporal Integration & Adaptive Synaptic Readout

Исследовательский этап после `4249c53230af3f932771e55227c2cc49b40412db` (Blue); common pin `aa05ed1a466d3bafdaa805b7366ef921a59d864a`. Штатная интеграция не изменена. Мы исследуем причинную передачу ролевой/временной структуры от HKB/GOA к физическим синапсам, D1–D7, спайкам и MESH; не дублируем HKB/GOA и не обучаем upstream receiver.

## Коротко — выводы для интегратора

**1. Новая геометрическая форма не обязана терять порядок, даже если совпадают линейные моменты.**

Проверены точные algebraic null8/null16 для предыдущего moment4. Новый signed cubic cycle-skew извлекает направление локальной траектории; аналитическое замыкание — математическая поправка, не физический дополнительный такт. 64D выход, отдельный канал абсолютного времени и provenance. Stage A innovation-gate недостаточно устойчив при timing shift. На свежих восьми synthetic worlds Stage B, null16, 128/128 обе стороны правильны на HELD, SHIFT и CYCLIC; prior moment около50%, random 95.70/59.77/55.47%, symmetric matched ≈50%. Stage C с 8 новыми seed повторяет 128/128 three-way и H4 core экономит 2/3 сложений смешивания, общий подсчитанный add/sub 6160 vs14352 при T16×2. Однако H4 роль-контекст хуже сильного prior; cycle block в 4/6 реальных архивных пар равен нулю. Не включать универсально. [Детальный temporal отчёт](temporal/REPORT_RU.md).

**2. Локальный физический барьер — не просто потеря семантической геометрии, а сам порог нелинейного перехода.**

В компонентной модели с раздельными FF и tree populations все сопоставимые redistribution и delay controls сохраняют дозу, но не изменяют spike/MESH. В co-located модели (FF+tree на одних нейронах, actual source classes) при общем контролируемом tonic challenge и исходных амплитудах **71/71 first changed spike events** temporal intervention при реальном совпадении per-tick total dose до первой развилки (max 1.91e-6); static65/65, permuted51/51. Не следствие добавленного суммарного возбуждения. Но вывод не равен обучению: 6 component seed, 360 repeated held query×tone пары; MESH distinct stock29, temporal31, static30, permuted29; adaptive delay32 vs fixed32 vs sham32. Собственной причинной эффективности temporal strategy сверх сильных альтернатив пока нет. При reference tonic 1.5 компоненты остаются в subthreshold. После первой развилки feedback может изменять raw dose. **152 192** выполненных component sample-ticks отдельно от Flat, включая повторные аудиты; это не количество самостоятельных организмов. [Компонентный отчёт](component/REPORT_RU.md).

**3. Нативный role-window — результат в отдельном отчёте.**

296 фактических новых CPU Flat ticks (56 acquisition +240 evaluation), два восстановленных заново владельца на ранее использованных seed13283/13289, словарь50 257, 24/24 real eventful MESH windows, 0/24 content и 24/24 немедленный естественный EOS. 160 direct positive, 32 stock zero-dose, 192/192 exact basal joins; 0 fallback, 0 planner deferred. 4/4 clock/no-op parity, 4/4 exact first prefix. На всех 4/4 structured-vs-reverse парах изменился реальный порядок, 16/16 matched delivered slot doses (max abs 1.013e-9, не побитово). 10/32 actual basal slots changed, 0/32 apical, все D1–D7 меняются на 4/4, soma 12/32; новых spike cells/source tags 0. MESH only rounding-level 1.469e-6 суммарно, на втором владельце bitwise без различия. Scores changed4/4, max .007412, один и тот же winner — не семантический прирост. Canonical vs reverse на втором владельце 2/2 matched order-changed, тоже zero new spikes и exact same MESH. [Нативный отчёт](native/REPORT_RU.md).

**4. ASAP causal utility gate: строить на реальном приросте, не на coverage.**

Аудит ранее исполненных 6 first prefixes: 6/6 уже доставили все допущенные роли; 14/14 measured-dose matched controls не изменили scores/content, 0 дополнительных role addresses over ordinary clock. Синтетический обучаемый controller: в 8 worlds зарегистрированная CAL-policy 1029/1536 vs paired ordinary clock893, repeat903, sham919 и сильный fixed964 при одинаковых 7136 abstract slots (dose exact paired; fixed dose отличается ~3%). Но 1/636 ранее правильных simple cases потерян; scramble 886 vs clock927, строгая квалификация не пройдена. Revocation 1536/1536 отказ. Без native receiver action disabled. [ASAP отчёт](asap/REPORT_RU.md).

**5. Граница совместимости с общей системой.**

Read-only `EvidenceRef` остаётся metadata-only, без source authority, execution или объявления фактического native event. Ultimate exact Map/observation, independently verified source/role/context; candidate/hypothesis ≠ fact. Orange SPA verifier + current lease, Purple exact source cut и sole numerical M, Yellow QualifiedPacket live Memory generation/epoch/address/mask/pins, NKB2 same source/activation/lease и реальные active/deferred addresses. Проверены 9/9 актуальных contract тестов на точных Ultimate и NKB2 источниках; positive live Orange/Purple/Yellow integration НЕ исполнена, wrappers fail closed. Ни второй памяти, ни fallback, ни переписывания query при старом ZAP. [Interop и receiver audit](interop/REPORT_RU.md).

## Что следует дальше

- Подтверждённое нативное различие в D1–D7 при неизменном апикальном контексте — аргумент за дозо-сохранённую co-located synaptic/dendritic специализацию и role-aware локальный feedback, а не усиление тока или принудительную генерацию.
- Cycle-skew/H4 использовать только диагностически при наличии геометрического сигнала. Нужна проверка на реальных разнонаправленных multi-role/source trajectories; отделить CA3 context и восстановление порядка от простого различения синтетических классов.
- Полноценный semantic efficacy gate ждёт настоящий upstream owner, восстановленный с полной точностью runtime/RNG/clock/CA3/projector/chart/source proofs; два независимых seed, полный словарь, одинаковый первый токен с разными корректными продолжениями, естественный EOS, сохранение old skills и равный физический бюджет. Старый Y575 зависит от внешнего chart и не имеет доступного полновосстановимого checkpoint. RACR aa05ed1 содержит transport smoke; generic CI Tests/UKC fail, syntax pass, не proof semantic receiver.
- Сохранить неизменный lease, native clock, source authority, одну итоговую MESH/SLL projection. До независимой квалификации default off, ни одного production merge.

[Воспроизведение](REPRO_RU.md) · отдельные reports и receipt SHA256 в подпапках. GPU/CUDA отсутствует, результаты CPU only. Ask to Test #22: 91 comments, новых запросов нет. Никакого повторения upstream обучения и доступа к private checkpoint.

**49/49 focused regressions** повторно успешно запущены в публикационном layout: temporal12, component8, native6, ASAP14, interop9. 360/360 canonical historical temporal streaming/batch comparisons; независимый verifier нативных aggregate receipts воспроизводит `METRICS.json`. Все SHA256 проверяются в `PUBLICATION_SHA256SUMS`, в каждой подпапке также оригинальные manifests.
