# G8c: реальный native token-occurrence marker salience, без writer authority

**Итог:** после восстановления точных коротких ref/mass токенов G8 удалось
легально изменить только их веса в нативном `Flat.compute_stimulus_vec64`
при неизменных BPE/site cardinality и бюджете каждого поля. Но ни fixed
marker, ни matched positive weight sham не пересекли порог выбранной CA3
геометрии для identity/ref, mass или orientation. Независимая модель V9 на
реальных `get_vec64` наблюдениях отказалась квалифицировать адаптивный
вариант. Не включать adaptive или fixed policy в production.

## Проспективный дизайн и реальные границы

Seed3559, actual CPU native Flat4×256, GPT-2 BPE50 257, exact runtime
87de8c34…, frozen method837bdcef…, source protocol c90e2326…, source pins в
`../blue_hmce_native_salience/SOURCE_PINS.json`. Torch2.14.1+cpu,
numpy2.3.5. G8c source protocol v2: 72 точных raw-byte источника, независимые
ref groups, FIT18/CAL18/HELD36, 2/2/4 exactly-one-factor pairs на каждый
из8 факторов. Сравнение трёх arms на одном pristine owner: G8 preserve_stock,
fixed marker, matched positive weight-sham. Нет target/teacher,
нет обучения ответам, нет native writer, нет нового relation acquisition.

144 actual native occurrence captures (72 каждого primary/fallback),
с точными native `get_vec64` 64D, исходными ACh weight, source byte BPE и
actual retained occurrence indices, pre-temporal normalised analog,
реальный temporal transmit. Actual V9 12 FIT trials primary и12 fallback:
**0/12 identity_set и0/12 quantitative passed в каждом**, none selected,
CAL evaluation not reached (cal=None); ни один adaptive coefficient не выпущен. Все144 fixed proposals frozen прежде held физического чтения;
no held tuning. Fixed marker donor budget сохраняет сумму положительных
весов в каждом отдельном ref/mass поле каждой стороны; exact positive
weight-sham использует те же budgets и ту же L1 величину изменения, без
специфической marker ориентации. Коррекция изменяет только scalar после
штатного ACh коэффициента настоящего `Flat.compute_stimulus_vec64`;
нативная последовательность, `get_vec64`, суммирование/нормализация и
единственный `_transmit_temporal_vector` сохранены.

## Независимый audit actual

108 held source reads (36/arm), все108 first eventful,432 физических
free ticks,216 full-vocabulary score receipts, 3/3 exact pristine restore
owner/W/tick. 144 actual intervention applications (72 fixed/72 sham,
primary+fallback по36 каждый),0 отказов. Проверено соответствие
реальным source bytes/BPE, exact occurrence scalar/ID/position и
frozen proposal digest, per-participant ref/mass conservation, отсутствие
изменения других occurrence weights, matched candidate/sham L1 и точное
соответствие actual pre-temporal analog (max tolerance2e−6), actual
transmitted vector byte SHA в source filter native stimulus и CA3 cleanup.
Медиана L1 fixed proposal primary1.6929/fallback1.5875 (точная matched
weight-dose sham), средние angles primary .03683 vs.03607rad,
fallback .03843 vs.03827rad; это matched positive weight-sham, **не**
claim exact equal-angle aggregate transport. В actual stock donor budgets
медиана суммарной ref-marker+R-prefix primary1.0/fallback0.5,
mass marker7.4644/7.4375. Малый доступный ref donor относительно mass
ограничивает эффект безопасного сохранения бюджетов.

## HELD causal source contrast

Median нормализованных фактических selected q unit distances; в скобках
число из4 пар с расстоянием≥sqrt(2(1−.985))=.173205 (native CA3 merge
threshold heuristic для нормализованного query, **не actual learned row
admission proof**; owner здесь pristine). Каждая пара отличается ровно
одним наблюдаемым исходным фактором.

| Factor | Preserve stock | Fixed marker | Weight sham |
|---|---:|---:|---:|
| opaque ref |.024093 (0)|.034034 (0)|.032664 (0)|
| mass |.037320 (0)|.049741 (0)|.054835 (0)|
| orientation |.036314 (0)|.040304 (0)|.041021 (0)|
| template |.235351 (4)|.243876 (4)|.240709 (4)|
| query |.230881 (4)|.236291 (4)|.231893 (4)|
| context |.225279 (4)|.228405 (4)|.233904 (4)|
| categorical |.257882 (4)|.261441 (4)|.257582 (4)|
| alias |.197651 (3)|.203618 (4)|.199925 (4)|

Наибольший selected norm-distance ref fixed .04502, mass fixed .06359,
orientation fixed .04914; все далеко внутри merge threshold. Нативный
read516D действительно изменён; median normalized read distance ref
stock/fixed/sham .01519/.03174/.02250, mass .03355/.04790/.05033,
orientation .03621/.03529/.04067. Само сохранение входных токенов stock
уже снимает exact raw/selected/read/score collisions всех32 held pairs,
так что повышение не эквивалентно ещё приобретённому знанию. Fixed marker
даёт небольшой ref-contrast gain над положительным weight-sham, но sham
лучше для mass/orientation, и ни один не проходит абсолютный критерий.
Template/alias sensitivity не автоматически желательна для semantic
invariance. Результат ограничен этим bounded owner, source panel, dose;
отдельная native acquisition и sequential A/B проверка отсутствует.

## Reproducibility

`../blue_hmce_native_salience/PROTOCOL*`, `run_native_salience.py`,
`native_weight_adapter.py` и exact source pins; launch manifest
`results/g8c_3559.launch.sha256`. Independent own audit
`audit_g8c_salience.py` verifies actual physical receipts and exact
source design; `results/g8c_3559.summary.json`. Raw full archive
71 566 222 bytes,403 JSONL lines SHA256
`07c6006f0a65e791045cbfe8650165a3ccfc168de5a9d3d5c2d8a609f0a0e16d`,
2 lossless gzip parts + index under `results/g8c_3559/`; audit repeated
from packed index byte-identical to raw summary. Actual native wall993.04s,
zero train ticks, release_permitted=False, exact pristine owner/W restored.
No GPU/T4 or measured hardware energy claim. No production/source/main edits.

Следующий содержательный шаг: не усиливать marker произвольным числом;
сохранять независимые source-key identity/role/facet addresses и
source-qualified post-cleanup cue с реальными native admission/read/credit
receipts. Для реального знания потребуются matching sham, independent
seed, actual training+free generation/EOS, exact prior retention.
