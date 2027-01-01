# Purple P51 — фазовая пластичность: доступность, содержание, прекращение

**Статус:** независимый повторный анализ опубликованных аудитов действительных нативных экспериментов, без новой симуляции, обучения, изменения runtime, logits, readout или источника. Никакого default. Веточная исходная привязка Purple `69a2b1a90c83e98840a9f255ed43c7bb7a7ae146`, common `4b3c39f0d51390fadbec9e7b0521d6777ab43c61`.

## Мотивация и механизм проверки

Нативный [V17f](https://github.com/GitMaxer/lane1beta/blob/50f7642b8ca8b684d7ec0fff5fd993620686b342/experiments/knowledge_core_unification/blue_hmce_engineering/V17F_READ_PHASE_LOCALIZATION_RU.md) при стабильных исходных CA3 bytes получил A24→3/24, B1/48; B teacher scored ONSET68/96, STOP31/96, хотя все 72 первые свободные решения eventful. Это мотивирует отделять **доступность события**, **правильное семантическое содержание**, **learned EOS** и **дозу записи**, а не трактовать отсутствие раннего EOS как новое знание.

P51 — отдельный постфактум квалификатор экспериментальных receipts. Не создаёт или подменяет native answers. При наличии подтверждённого A admission и matched B held case inventory классифицирует каждую первую фактическую native decision: unavailable (отдельно), immediate learned EOS, точное содержание+EOS, correct first incomplete, wrong old label, wrong new label, другой ответ, с EOS или без него. Для неизвестных/конфликтных запросов не предполагает целевого content: измеряет отдельно immediate EOS, отсутствие события и unsupported content first. Последнюю категорию нельзя трактовать как доказанную ложную source authority; корректность разрешения источника требует собственных физических receipts. Нельзя считать silence валидной abstention.

Анализатор сверяет:
- Два SHA256 точных опубликованных audit-final.json, наличие трёх matched arms, общий acquired A owner и зафиксированное восстановление, точные отдельные post-arm owner IDs, одинаковые 960 B physical train ticks.
- Каждая arm: 24 A и 24 B (16 train, 8 held), 3 negative cases; отсутствие дублирования, совпадение key/expected/split между arms, неизменность всех acquired A cases, восьми B held before-B cases с 0/8 correct; старые и новые label inventories не пересекаются.
- Фактический W-path ONSET и STOP, конечные totals, declared cap, per-phase spread ≤1e−6; сравнение teacher eventful/nonzero (не путать с correctness или одинаковым actual update).
- Попарные переходы одного и того же B case из каждой control в phase, отдельно train/held, покрытие каждого из четырёх B labels, строгий совместный behavioral gate: A24 и B24 exact, 3/3 immediate-EOS negatives. Даже успешный behavioral gate не был бы sufficient для promotion без независимых authority gates.

## 306 terminal cases (144 A, 144 B, 18 negative)

| Seed | Arm | A exact/24 | B exact/24 (held/8) | B immediate EOS | B wrong OLD first + learned EOS | Negative unsupported content first/3 |
|---|---|---:|---:|---:|---:|---:|
|3679|slack|21|0 (0)|24|0|0|
|3679|matched angular sham|21|0 (0)|24|0|0|
|3679|phase|24|12 (4)|0|12|1|
|3681|slack|24|0 (0)|24|0|0|
|3681|matched angular sham|24|0 (0)|24|0|0|
|3681|phase|24|0 (0)|3|21|3|

Все B first decisions eventful во всех arms. В 3679 обе controls immediate EOS→phase exact 12 (8 train/4 held) и immediate EOS→wrong OLD label+EOS 12 (8/4); из четырёх новых labels выучено только два (6/6 каждый). В 3681 попарный переход из каждой control: 21 (14 train/7 held) в old content+EOS, 3 (2/1) remain immediate EOS. У 3681 все три negative cases в phase имеют unsupported first content; оба controls закрываются native EOS. У 3679 один такой negative в phase, оба контроля 0. **Снижение преждевременного EOS воспроизводимо, а новая ассоциация нет; ухудшение negative behavior наблюдается на обоих owners.** Это поведенческий false emission, не доказанная утечка источника. Ни один arm не проходит strict gate.

| Seed | ONSET teacher scored (slack/phase/sham) /96 | STOP teacher scored /96 | ONSET W path spread | STOP W path spread |
|---|---|---|---|---|
|3679|91/90/94|69/75/83|1.062e−8|1.239e−8|
|3681|73/78/72|51/50/39|7.777e−9|7.301e−8|

Пересчитаны из per-arm aggregate actual event receipts, сопоставленные case-level outcomes; сами raw sharded streams не перепроверены. Event counts не equal-dose; equal W path зависит от данного audit/фиксированного protocol, не равенство W final matrices, route/physiology, time-of-write или энергии. Два seeds — две независимые воспроизводимости, 24 case внутри seed не 24 независимые модели. A admission различается (96 vs 192 lessons), calibration cap и когорты различаются тоже — нельзя объяснить разницу единственной переменной.

## Следующий этап (предлагается, пока не выполнен)

Использовать существующий общий Native Source×Phase Retention harness только после реального acquired A gate на fresh preregistered owners. Для каждого согласованного B content teacher и STOP при тех же источнике/owner/фазе зафиксировать actual event, winner, полный first-score hash и **target vs EOS и target vs next strongest non-EOS including OLD labels**; при недоступности mark unavailable, никакого искусственного score или STOP credit. При posthoc audit использовать истинный target только для измерения, ни разу не для выбора inference. Выделить локальную причину у нового content: неверный старый победитель при положительном target-vs-EOS margin не устраняется одним suppression EOS. Приемлемое обновление требует превосходства над обоими controls на joint old+new paired held exact+learned EOS, отсутствие роста unsupported content и отдельные native authority checks. Для настройки лечения не использовать эти held labels или повторные выборки с известными outcomes. Перед новой тренировкой разделить downstream feature drift/route/W гипотезы на one-factor same-owner controls. Не вводить forced wait/EOS adjustment.

## Воспроизведение

Первичные источники:
- [3679 audit-final.json](https://github.com/GitMaxer/lane1beta/blob/b30c3bef69de1131c0f250715fdd94b846248352/ask-to-test/wave5-independent-8207219056/phase/run3679/audit-final.json) SHA256 `62b599c43e1828de481b2fd7d68e3fe636dad29b6e14b353a613473e452d9bb0`.
- [3681 audit-final.json](https://github.com/GitMaxer/lane1beta/blob/d76ce02f21ab54aac9d0824f525f587cfcfbd093/ask-to-test/wave5-independent-8207219056/phase/run3681/audit-final.json) SHA256 `8ac190e2c0b625bee488bd5f7f38ed12ed4c47cf72e9ca92791aabaa4ca9ba1c`.

Сохранить **точные байты** источников как audit-3679.json и audit-3681.json в рабочий каталог. Не нужно копировать в Purple собственные архивные документы другого исследования.
```bash
PYTHONDONTWRITEBYTECODE=1 python audit_phase.py /path/to/audit-3679.json /path/to/audit-3681.json > local-results.json
cmp local-results.json RESULTS.json
PHASE_AUDIT_DIR=/path/to PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_audit_phase
```
15/15 tests passed, including duplicate/owner mismatch/dose mismatch/inconsistent event/changed held baseline/corrupted pinned data refusals. Stdlib only, output deterministic SHA256 `02c61a5f661b82772de4ca2499e7e546946efb577adef6126b3ce3df24409a40`. Native archived owner audit and synthetic malformed-receipt tests are different levels of evidence.
