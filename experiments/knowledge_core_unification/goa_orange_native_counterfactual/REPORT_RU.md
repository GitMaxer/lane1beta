# GOA-Orange N2 — source-only causal physical read, G05 → existing RACR

**Итог:** после квалифицированного G05 выбора настоящих приобретенных source roles одна только замена выбранной роли при точном входе/CA3/Θ и одинаковом бюджете физической дозы действительно меняет локальные дендритные ветви и соматическое напряжение. Но это **не** доказательство преимущества правильного источника в языке: MESH изменился только на уровне ≈1.4×10⁻⁹ RMS, спайки/итоговый ответ не изменились ни в одном сопоставимом контрфакте.

## Источник и контрфакты

Публичный G05 source qualification pin `00ed3dd04f1d9cf0c83ca91e8f2dcac43918a212`; 15 точных blob/SHA входов в `SOURCE_PINS.json`, native runtime, HKB, ZAP и декодер не менялись. В отличие от прежнего N1 random-code transport smoke, здесь h64 из **реальных** `get_vec64` токенов наблюдаемой последовательности, соответствующие 24/24/16D role slices нормализованы отдельно. Роли заданы структурой тестового входа, не автономно распознаны организмом. Native урок реконструирует саму наблюдаемую последовательность `ace`, `bdf`, `gha`, не произвольный внешний класс: никаких answer-label координат или выходных баллов в GOA/выборе. Три независимых tiny Flat seed 13031/13037/13041 (2×32, 9 зарегистрированных токенов; не полноценная GPT-2 генерация).

Actual acquire: **6/9** страниц, третья последовательность не дала native token update во всех трех владельцах. У 13037 две страницы реально оказались в разных зонах (1 и 0), поэтому эта парная equal-zone проверка **отказана**, никакого переноса/форсирования. У остальных двух владельцев выбрана первая фиксированная one-zone пара, обе страницы зоны 1. G05 `LocalReadingSession`/`select_native_roles` квалифицировал точное совпадение исходного источника во всех трех ролях во всех 4 допустимых cold/warm состояниях. Суммарно 24 role fields / 2,048 payload bytes, 0 pair blocks; 4 чтения page-authority в LocalReadingSession, плюс 4 explicit qualification calls (внутренние native prepare проверки отдельно, не считать это полными обращениями ко всей HKB). Ни C, ни ZAP не переписаны.

Контрфакты: точно совпавший источник; все три роли другого текущего источника; **только relation другого источника**, object/context неизменны. Static C оставляет stock ZAP source-independent; positive/zero/shortfall и реальный lane/zone/tick фиксируются. У каждого владельца cold post-acquisition и 64 общих теплых тика без пластичности (65 и 64 спайка, 140 и 113 native local-MESH source tags; tracked-Θ и HKB идентичны). Внутри каждой панели все arms от одного строгого native runtime rollback parent + RNG + HKB fingerprint. Доказательство по всему текущему parent, а не только по выбранным tracked-Θ.

Сначала естественная stock доза во всех 3 arms. Затем отдельный, явно диагностический downward-only control, 80% минимума естественных капов в общих positive role/time slots, одинаково все arms. Никогда не создавать dose при отсутствии lane или недостатке физиологического допуска. Контроль не меняет неизменяемые native source files, default bridge/PhaseGOA или native декодер. Это не production feature. Весь физический бюджет учитывается, включая natural calibration, repetition, acquisition, общие warm ticks и old-stock probes.

## Измеренные результаты

| Показатель | Результат |
|---|---:|
| Владельцы / полностью сравнимые | 3 / 2 |
| Actual acquire | 6/9 |
| G05 live source selection, среди допустимых equal-zone панелей | 4/4 |
| Холодных / теплых physical panels | 2 / 2 |
| Контрфакты с одинаковым набором положительных слотов, requested dose, фактической FP32 нормой, входом, CA3 history, presented inputs, ticks | **8/8** |
| Сопоставленные positive dose slots / совпадение basal bytes | **72/72** |
| Максимальная разность суммарной фактической дозы | 3.35×10⁻⁹ |
| Ветки расходятся при смене геометрии, строго в текущей source zone | **8/8** |
| Первый изменившийся branch V tick = первый изменившийся role geometry tick | **8/8** |
| Relation-only: prior object pulse и все branch состояния до нового relation tick точны | **4/4** |
| RMS branch V | 0.00203–0.02270 (relative RMS 2.90×10⁻⁵–3.20×10⁻⁴) |
| RMS dendritic V / soma V | 0.000723–0.003118 / 0.000131–0.001050 |
| MESH bit differences | 2/8, только warm seed 13031; RMS ≤1.44×10⁻⁹ (около численной границы) |
| Native spikes / final_source tags / output изменились | **0/8 / 0/8 / 0/8** |
| Stock vs zero-dose observe / unrelated stock before-after полная физическая точность | 4/4 / 4/4 |
| Физические тики всего | **730**, включая 128 stock warm ticks |
| Свободные arms | 40, 10 пустых ответов `learned_eos`, 0 `no_mesh_event` |

Нативные исходные ответы в четырех сравнимых панелях (ID, не оценка правильности): 13031 cold `[2,4,0]` `token_budget`, warm `[4]` `learned_eos`; 13041 cold `[]` `learned_eos`, warm `[0,0,4]` `token_budget`. Все сопоставленные контрфакты сохранили те же выходы. Прежняя unrelated stock реакция после диагностического scope битово идентична, но это **не положительная квалификация сохранения старого навыка**: независимого semantic target/старого корректного ответа здесь нет. Не путать отсутствие `no_mesh_event` с успешным содержательным ответом.

Native read elapsed (включает strict rollback/наблюдение, не все outer bridge overhead) на совместно загруженном CPU: matched-source ~684 ms, wrong-source ~553 ms, relation substitution ~618 ms, stock ~656 ms; это 4 панели разных длительностей, **не** измеренный устойчивый прирост скорости. Все arms сохраняли тот же live C/HKB, нет новой персистентной памяти. Сжатое техническое свидетельство (`RESULTS.json.gz`) 242.5 KB вместо 1.35 MB JSON; только контролируемые fixture IDs, SHA и сводки actual arrays, без приватных checkpoint/данных. Numeric RMS вычислено на сырых actual tensors до компактной сериализации.

## Вывод и следующий критерий

GOA source choice реально достигает физического контура **с временной и пространственной локальностью** (роль → момент активации → локальная ветвь), но полезность источника не показана. При одинаковой дозе wrong-source тоже меняет branch V, а downstream discrete spikes/response остаются неизменными. Не расширять размерность C или усиливать дозу до получения independent positive native controls: это будет только более сильное неспецифическое воздействие. Следующий физический вопрос — найти endogenous состояние около существующего spike threshold, где изменение source direction локально меняет **source-specific event** без повышения общего возбуждения; сравнивать действительно независимые source identities, одноактовую causal locality и old-response retention, не target-aware подбор. Не активировать в production.

## Воспроизведение

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q \
 experiments/knowledge_core_unification/goa_orange_native_counterfactual/test_counterfactual.py \
 experiments/knowledge_core_unification/goa_orange_native/test_role_bridge.py
python -m unittest -q experiments.knowledge_core_unification.goa_orange_integration.test_native_selection
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_native_counterfactual.counterfactual
python -m experiments.knowledge_core_unification.goa_orange_native_counterfactual.aggregate \
 experiments/knowledge_core_unification/goa_orange_native_counterfactual/RESULTS.json.gz
```

4 новых компонентных теста + 20 N1 bridge = 24/24 pytest; 4 G05 native selection unittest = 4/4. Actual 3-seed counterfactual separate from component tests. G05 source code/fixtures materialized exactly from linked branch pin, no changes to them committed here. No guard bypass.
