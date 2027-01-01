# BLUE — Causal Adaptive Readout & Semantic Deepening

## Резюме и границы

Baseline: shared `b22c96fe537a6635ec2b9d9e8571e33ce9abc07b`, предыдущий Blue `4e1b0bb15a95646c4b07ae7f9ee221c199444e0b`. Новые механизмы отдельны от основного runtime. В этой итерации **0 новых физических Flat-тиков**: реальный upstream завершился, но автономного квалифицированного checkpoint нет. Повторять его обучение не стали. CPU NumPy 2.3.5 / Python 3.12.16; Torch/CUDA в новом локальном окружении отсутствуют. Все наблюдения native ниже получены из уже существующих подлинных CI receipts, а не новых запусков. Не считать 16/16 исторического bound scaffold доказательством самостоятельного осмысления.

### 1. Причинное обучение ASAP

Реализован `paired_utility/paired_utility.py`: одинаковый исходный snapshot, одна объективная метрика фактически полученного продолжения + естественный EOS, одинаковый дополнительный work/tick, явная цена, FIT без утечки источников, независимый CAL и отказ от неоднозначного выбора. При инференсе только наблюдаемые признаки и глубина; target доступен исключительно evaluator/FIT. Каждый следующий синтетический шаг использует предыдущий результат. Проверено 8 регрессий.

| Панель HELD | фиксированные 2, тот же обученный выбор | адаптивный depth + выбор | sham | одно чтение |
|---|---:|---:|---:|---:|
| 8 миров, 1536 примеров | 831 | 927 | 651 | 748 |
| новые 8 миров, 1536 примеров | 835 | 936 (CAL-политика 935) | 645 | 759 |
| те же свежие миры, сдвинутые диагностические признаки | 612 | 643 (CAL-политика 647) | 657 | 759 |

Каждый matched двухпроходный/adaptive/sham вариант использует ровно 3072 **условных** считывания. В свежей панели random fixed2 626/1536; generic reread 634/1536. Первая панель: adaptive complex 392/915 против 333/915 у fixed; simple 535/621 против 498/621. Вторая: adaptive complex 402/897 против 346/897 fixed, но simple 534/639 против **579/639 у single**. Новая проверка подтверждает пользу **выбора специализированной операции в искусственно заданной модели**, не универсальную глубину; чувствительность к сдвигу диагностических признаков существенна. Симулятор специально генерирует action-selective evidence, поэтому это не нативный результат. Признаки не должны содержать oracle class/operation labels или выводы evaluator.

Дополнительная попытка `paired_utility/constrained_spend.py`: не принуждать дополнительное вычисление ради точного исчерпания квоты, расход является верхней границей; CAL требует сохранить простые ответы относительно single и улучшить сложные относительно matched randomized fixed2. Ещё восемь независимых миров, 1536 HELD. Все 8 CAL gate разрешили использование. На HELD: adaptive 854/1536 vs matched fixed2 778/1536 при 2115 условных считываниях (на 31.15% меньше, чем 3072 у полного fixed2); single 728/1536 при 1536. Сложные 307/914 vs 250/914; простые 547/622 vs 528/622, но single 559/622. **Критерий сохранения простых ответов относительно single снова не выполнен** (-12). Поэтому не включать как универсальный механизм. Фиксированный control распределяет ровно реализованный бюджет по случайной, независимой от ответов очереди. Не использовать HELD для дальнейшей настройки порога. Метрики — числа в искусственной модели, не реальные тики/энергия.

### 2. Квалификация NKB-1 (реальные upstream CPU receipts)

- [NKB-1 run 53157660319](https://github.com/GitMaxer/lane1beta/actions/runs/53157660319), точный source d6df94eef10b6ae964ea5e718c098051183d3dc6. Все 10 trained-native jobs (2 seed × stock/flat/B/C/CB) завершены: 16/16 bound qualification, 8/8 пар EOS-versus-content; после дополнительного обучения 8/16, 0/8 пар. Это сводки CI. Сырые stock receipts обоих seed проверены независимо.
- [Corrective run 53158934135](https://github.com/GitMaxer/lane1beta/actions/runs/53158934135), b22c96fe; три руки одного seed4547: stock/flat/CB. Нативный typed-source порт теперь достигается на 16/16, в том числе 8 без legacy witness. Все три совпадают в финальных токенах. Сохранены 8/8 старых, новые 0/8 с полным ответом, 0/8 EOS. У новых правильный первый 2/8, правильные первые два подряд 0/8. 4 настоящие пары с разными **лексическими** продолжениями: 0/4 обе полные. В предварительной квалификации 8/8 были разницей только EOS против второго токена, настоящих двух lexical различных продолжений **0**.
- Native unassisted stock на seed4547 и4561: 0/16 exact и 0/16 естественных EOS в каждом; first 3/16 и 7/16. Никакого автономного prequalified owner. В ZIP только native.json и native.log, без restoreable checkpoint.
- Равенство initial W не гарантирует равенство pretrained W: в corrective все три pretrained W и runtime fingerprints различны. Финальные тики 208 на руку; 44 окна, 176 портовых кадров и 132 operator calls, однако stock 240 нулевых доз, CB 240 ненулевых (сумма 1.345605), flat 176 ненулевых (0.573556). Это не matched-dose counterfactual. Сравнение не доказывает причинную полезность.

`qualification_gate.py` пересчитывает фактические ids/finish, отличает EOS-vs-token от distinct-lexical пары, требует raw unassisted full-vocab и явный checkpoint; 9 регрессий. JSON `upstream_qualification.json` содержит точные SHA256 каждого JSON и сводки пяти receipt. Это строгий аудит доступного формата, поле checkpoint_available=false означает отсутствие checkpoint в этих артефактах, а не невозможность в природе.

### 3. Локализация MESH / чтения

`continuation_localization.py` сравнивает старую и новую целевую последовательность по неизменным key для offline evaluation; эти данные не подаются в ASAP. В corrected seed4547 восемь новых формулировок соответствуют четырём различным HKB sources. **На каждой из 3 позиций всех восьми запросов исходный drive и post-CA3 hash совпадают (1/8)**. В CB и flat физический read и полный score digest различаются (4/8), в CB портовые Mesh траектории 3/8, 3/8, 4/8; при этом все восемь дают один и тот же неверный трёхтокенный ответ, EOS не возникает. На 24 из 24 новых token positions в каждой руке есть physical event и ненулевые spikes, то есть это не отсутствие спайков. На seed4561 legacy stock 4 различных drive и scores, 0/8 полных новых, 1/8 первые два правильны, 0/8 EOS. Наблюдение локализует потерю селективности для seed4547 между различием typed source и победителем readout. HKB добавляет различия в physical read/scores, но пока не меняет выбор. Это **не** доказательство уникальной причины в CA3, Mesh или W, поскольку upstream не выполнил exact matched owner intervention. Не считать изменение хеша доказательством содержания.

Следующая реальная проверка: один prequalified frozen owner, одинаковый initial physical prefix и полное состояние CA3, целевой token только offline. До начала каждого дополнительного прохода наблюдать реальные кадры, спайки, local HKB distances, chemistry и prior delivery. Новая область vs повтор уже прочитанной vs random region vs dose-matched permuted geometry; одинаковые действительные тики, операторные вызовы, routing constraints и дозы. Один decoder вызов после объединённых последовательных волн; EOS естественный, stop/recovery отдельно. Измерять простые, сложные, pairs с одинаковым первым правильным токеном и действительно двумя разными lexical продолжениями, удержание старых. Сначала controller выбора операции при fixed depth, потом эксперимент с адаптивной глубиной. Никакого доступа к expected при выборе.

### 4. GOA: read-only навигация

`goa/goa_navigation.py` использует существующие NativeKnowledgeCore, страницы и реальные типы lane. Никакой второй HKB, не меняет долговременную геометрию, не пишет W. Fact: непрочитанные прямые компоненты наблюдаемой страницы; role: локальное поле с минимальным наблюдаемым resonance; trajectory: две адресуемые interaction tiles в порядке. Это кандидаты локальных запросов, **не** семантическая верификация факта/причинной траектории и не обучаемая GOA целиком. Подлинность lane evidence должна обеспечиваться нативным владельцем. Строгий immutable fingerprint, source/owner/prior, бюджет, matched per-lane dose и отказ. Контрольные 3+3 операции и 36 проверок отказа, exact NKB math импортирован, fake physical receipts, 0 физических ticks.

Реальная точка стыка с MESH: `native_knowledge_port.Window` уже привязан к одному физическому токену. `Window.finish` видит все кадры **после** полного окна. Нельзя открывать второе окно той же позиции: session помечает ambiguous, что важно для корректности обучения. Нужен узкий наблюдающий callback после фактического завершения первой волны внутри того же Window, который отдаёт completed frame data и delivery ledger, затем выбирает порядок оставшихся lane в существующем naturally active zone, без фиктивной активации, не меняя CA3, HKB, W или декодер. После следующей волны штатный temporal Mesh интегратор получает все исходные кадры вместе и выполняет одну полную проекцию. Предыдущий Blue уже доказал паритет partition и способность доставки новых lanes без semantic gain; этот этап не дублирует их и не утверждает, что callback внедрён. До появления квалифицированного owner оставляем только проверенный диагностический API и протокол.

### Воспроизводимость

```sh
python -m unittest -v test_qualification_gate.py
python qualification_gate.py receipts/*.zip --output upstream_qualification.json
python continuation_localization.py receipts/*.zip --output continuation_localization.json
cd paired_utility
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_paired_utility.py
OPENBLAS_NUM_THREADS=1 python paired_utility.py > receipt.json
OPENBLAS_NUM_THREADS=1 python independent_stress.py > independent_stress.json
OPENBLAS_NUM_THREADS=1 python constrained_spend.py > constrained_spend.json
```

GOA: запуск `PYTHONPATH=<exact upstream checkout>:goa OPENBLAS_NUM_THREADS=1 python -B goa/test_goa_navigation.py`. ZIP не дублируются в Blue; original Actions artifact IDs, SHA256 и опубликованные агрегаты позволяют воспроизвести аудит. Ни main, ни multidimensional не изменяем. Решение об интеграции только после native continuation gate, реального causal matched сравнения и независимых seed.
