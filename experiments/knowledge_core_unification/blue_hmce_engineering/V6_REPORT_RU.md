# V6 — общие координаты идентичности и направленная ролевая траектория

## Инженерный кандидат
`trajectory_v6.py` отделяет стабильный набор участников от направления действия. Только литерально наблюдаемые ref и поля A/B, оба грамматических участника V4; роль известна **из ограниченной заданной грамматики**, это не самостоятельно освоенная семантика. Для двух постоянных V1 anchor a,b кандидат содержит симметричный канал (a+b)/√2, антисимметричный (a−b)/√2, направленный path sketch (a⊗b−b⊗a)/√2. При перестановке участников общий identity-канал неизменен, role/path меняют знак; индивидуальные V1 anchor неизменны. Наблюдаемые независимые факты A/B имеют отдельный общий и направленный каналы; alias остаётся в исходном receipt, но не перезаписывает геометрию stable ref. Буквальные query/context — отдельные координаты, вопрос не выбирает участника в геометрии. Один тип отношения parcel_transfer задан грамматикой; не утверждаем универсальную семантику любых отношений или траекторий.

Конфигурируемый 64D layout по умолчанию 16+14+12+8+8+3+3, не 8×8. CountSketch фиксированный, 2400 bytes indices/signs, 1024 bytes global sham arrays, два outer product 20×20 (800 scalar multiplications +400 subtracts) на источник; это расчёт операций, не измеренная энергия/физические такты. Общая и локальная карта V2 остаются отдельным optional support; при квалифицированной карте V6 ограничивает только A/B residual (≤.25), повторно проверяя независимый структурный gate. Не менять core identity/role/path. Без V2 local admission используется общий candidate, а НЕ claimed contextual adaptation.

`balanced_windows` разбивает исходные V4 24 конфигурации на две группы по 12 на ref-family (каждое окно имеет 50/50 каждого фактора и target parity, без выбора по результатам). Transactional V5 ledger, FIT/CAL независимые ref groups, запрещены duplicate bytes/revisions/split leak. V6 common gate требует ≥2 isolated pairs и ≥2 independent groups на каждый из 8 факторов в каждом split, min orientation cosine distance .15, exact identity/path sign constraints, exact alias/template invariance, строгие factor-specific changes. Первое окно не содержит отдельных однофакторных пар по некоторым осям и не допускает candidate; после двух окон пары становятся доступны. Не обучаем читатель/target decoder этим gate.

**По умолчанию выключено.** Даже `TrajectoryConfig(enabled=True)` разрешает только sidecar: `transport(raw,actual_q)` возвращает исходные 64D bytes без изменения плюс immutable `geometry` 64D и receipt. Физический transport требует отдельного явного `allow_transport=True` и режима candidate/global_sham/source_scramble. Stock/refused/unknown source и неподтверждённая геометрия → точный stock query. Matched candidate/sham сохраняют норму и угол .25 rad; sidecar не меняет native query и не выполняет native writes, но без реального owner-loop **не доказывает event availability**. Это важно после native seed3389, где matched-angle sham превзошёл adaptive и имел больше eventful reads; нельзя отождествлять расстояние и нативное обучение. Global signed-permutation sham неизбежно сохраняет intrinsic distances, source-specific scrambled sham — дополнительный контроль разрушения соответствия, не замена matched global sham. Export snapshot содержит точные sketch arrays, source support, config, CAL gates, SHA, detached execution_permitted=false.

## Локализация отказа V5 chart и инженерная поправка
V5 меняет V2 routing на literal situation, но наследует удаление **всей** context-координаты в local fit, включая независимо меняющийся query, тогда как shared получает query+situation. V6 `CommonCoordinateChart` использует query-only coordinate как в shared, так и local fit, centered FIT/CAL prediction и optional local transport. Ситуация исключена только из context-coordinate; реальная наблюдаемая path-последовательность сохранена. Одинаковое preprocessing устраняет смешение сравнений, не ослабляет пороги V2. Дополнительно контроль независимых сбалансированных окон вместо фиксированной ориентации на окно. На 6 V4 source worlds (3 seed × A/B) 24 route-window попытки у каждого метода:
- исходный V5, balanced windows: mean centered CAL shared 1.1877, local 1.4548, FIT gain −.4637; 0/24 qualified;
- V6 common-coordinate repair: shared 1.1857, local 1.4963, FIT gain −.5732; 0/24 qualified.
Поправка **не** улучшила локальную карту. На V4 ситуация намеренно независима от остальных факторов, поэтому положительного локального gain ожидать не следует. Баланс окон не спасает отрицательный эффект.

Дополнительные контрфактические source-only laws, свежие seeds3681/3697, 256 источников FIT/CAL на law/method: global A/B parity связь одинакова для двух контекстов; contextual law A/B parity меняется на противоположную с literal situation. 2 окна ×2 context ×2 seed =8 route-window attempts на law/method. Ни одна карта не прошла V2 gate даже при контекстном позитивном контроле. Mean CAL:

| law/method | shared | local | local coeff | same-cap shared coeff |
|---|---:|---:|---:|---:|
|global V5|1.1281|1.3609|228|244|
|global V6 repair|1.1261|1.3587|244|244|
|contextual V5|1.1382|1.3394|228|244|
|contextual V6 repair|1.1363|1.3372|244|244|

Contextual V6 по назначениям A/B/role/path: shared 1.111/1.185/1.007/1.242, local 1.085/1.601/1.000/1.662, same-cap shared 1.111/1.601/1.000/1.662. A получает лишь ~2.3% улучшения, absolute error1.085>0.8; B/path ухудшаются, общего выигрыша нет. Это подтверждает, что неправильный feature mismatch не единственная причина: broad all-factor bridge architecture, actual coefficient budget, split/signature aliasing/role/path nuisance также ограничивают local fit. Equal-cap diagnostic shared видит накопленные данные, local только текущее окно; не равное число наблюдений и не claim matched-energy. Не ослаблять gate; следующий кандидат — отдельный A/B property-only context operator в canonical measured coordinates, с независимой калибровкой и same-cap control, не весь raw path как target. 

## Source-only результат role geometry (не native)
6 worlds, каждый FIT48/CAL48, independent held64 (unknown refs, **geometry diagnostic only**), composition eval-only32 известных ref. Common gate 6/6, local 0/6. Все held one-factor пары независимо измерены; источник может повторяться между факторами, пары не являются независимыми физическими опытом:

|фактор|пар|V5 average cosine distance|V6|global sham|source scramble|
|---|---:|---:|---:|---:|---:|
|orientation|72|.36698|1.07434|1.07434|.97703|
|template|72|.19942|0|0|1.01599|
|alias|48|.02468|0|0|1.01242|
|context|48|.05039|.01313|.01313|.99302|
|query|48|.16529|.03186|.03186|.99759|
|quantitative|96|.00349|.00488|.00488|1.01861|
|categorical|96|.02599|.10369|.10369|1.00045|
|identity_set|192|.22915|.39563|.39563|.98799|

Все 72/72 template и 48/48 alias пары V6 exact equal, role swap различим, stable anchors сохранены. **Global sham идентичен по всем intrinsic distances**: улучшение геометрического контракта относительно V5 не является преимуществом над dose-matched sham в живом decoder. Обе архитектуры имеют разные fixed structures/коэффициенты, не equal-energy. Source scramble отличает почти все пары, но разрушает требуемую инвариантность. Для 96 known relation paraphrase sources (16×6) nearest full и core L2=0. Для 96 novel relation combinations mean nearest full L2=.19761, **core L2=0 у всех 96**: новая комбинация в этой конкретной V4 панели сводится к новому контексту при уже виденном core, поэтому не считать это тестом новой связки ролей/фактов. Для более строгой проверки создать и оценить действительно unseen cross-role/fact сочетания известных независимых ref при фиксированном context. 

Mechanical 64D boundary with **synthetic base query**, 1152 sources ×4 arms =4608 receipts: 768/768 known refs qualified common, 384/384 unseen ref exact stock candidate/global/source scramble; все 1152 sidecar exact stock; max active norm discrepancy 1.516e-7, angle discrepancy1.543e-8. 0 реальных native read/write в V6, 0 claimed learning/retention/EOS improvements. 10/10 unit checks (7.014s), включая first-window refusal, byte-exact sidecar default, second opt-in transport, source leakage, stable identity, exact role antisymmetry, source geometry invariance, 64D layout, sham equality, tampered snapshot reject. 

## API и воспроизводимость
```python
m = RoleTrajectoryV6(TrajectoryConfig(enabled=True,seed=3643)) # physical transport disabled
for w,rows in enumerate(balanced_windows([s for s in inventory('A') if s.split in ('fit','cal')])):
    m.observe_window(rows,w)
receipt = m.transport(actual_source_bytes, actual_native_q_float32_64) # sidecar; actual q untouched
# receipt.geometry contains 64D source-only candidate; never write native W or CA3 by this call
```
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_trajectory_v6.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 audit_v6.py --out v6_result.json
sha256sum -c V6_SHA256SUMS
```
Все source pair receipts, реальные gate metrics/параметры, независимые seed laws, отрицательные локальные результаты в v6_result.json. Никаких изменений V1–V5 или main.
