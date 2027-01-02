# GOA B03 — наблюдаемая независимость источников и bounded corroboration

**Итог:** дополнительная глубина с консервативной пониженной
уверенностью убрала прирост ложных доказательств на двух обычных
панелях, сохранила простые ответы и точный fallback при заметном
drift. Но сама выборочная проверка источников **не обогнала
сопоставимое случайное понижение статуса**, а при скрытой общей
ошибке номинально независимых источников потерпела неудачу.
Полноценная независимая проверка всего пути не помещается в
остаточный бюджет. **HOLD для нативной интеграции и заявления
о source reliability.** Полезно сохранить разграничение
локального подтверждения, полной независимости и гипотезы.

## 1. Механизм B03

Замороженная схема B02: observed-only FIT, один сильный refine,
8/16/24 probe slots, protected simple=16, независимый contextual
OOD guard, общий кредит 16N и отсутствие prefix borrowing.
На HELD ни маршрутизатор, ни OOD, ни corroborator не читают
скрытую истину. Отдельный регрессионный тест ставит ловушку
на `World.truth` во время FIT/inference/selection; hidden
truth массив используется исключительно после фиксации всех
выходных решений при независимом scoring.

Для проверенных наблюдаемых row source ID задана явная
fixture lineage (root). Разные ID могут принадлежать одному
root. Прямая и композиционная запись могут совпасть при
общем происхождении: это не независимые свидетельства.
В FIT калибровке на отдельных субъектах измеряется agreement
двух путей только при disjoint roots; score = (agree+1)/(n+2).
Это симметричный наблюдаемый показатель согласия, **не**
правильности конкретного источника.

Corroboration включается только для доказательства, впервые
достигнутого после >16 продуктивных проб при бюджете 24.
Простые запросы и прежние доказательства не затрагиваются.
Всё чтение дополнительных альтернатив действительно
оплачено оставшимися edge/candidate/empty probes.

- **None:** исходный guarded depth.
- **Repeat same:** повтор того же источника/пути, даже совпавший
  результат не независим. Контроль.
- **Alt allow alias:** альтернативная цепочка, допускающая общий
  source root как подтверждение. Намеренно слабый/некорректный
  критерий независимости.
- **Independent one:** выбирается один наиболее рискованный
  доступный шаг по наблюдаемой FIT agreement и средней
  стоимости чтения. Проверяется альтернативный прямой либо
  композиционный путь с disjoint lineage. При совпадении
  сохраняется условное доказательство с локальным corroboration,
  но не заявляется независимость *всего* пути.
- **Independent all:** каждый шаг должен иметь независимую
  альтернативу. Если хотя бы один не квалифицирован — полной
  независимости нет.
- При обнаруженном противоречии/конфликте — отказ. При
  отсутствующем/алиased/непомещающемся evidence — графовая
  гипотеза, не доказательство.
- **Blind downgrade quota:** те же количество демотированных
  extra-доказательств/отказов, случайно распределённое среди
  extra-результатов без held labels. Сопоставимый proof coverage,
  проверяет не является ли эффект простым снижением уверенности.
  Дополнительно посчитано точное математическое ожидание
  этого random control (posthoc sensitivity, не обучение).

Источник-строки и lineage читаются в явной локальной
модели, нет production source authentication. Модель не
доказывает, что объявленные disjoint roots действительно
независимы.

## 2. Независимая confirmation

Seed 2027010227; 12 FIT + 12 HELD + 12 overt DRIFT миров,
384 запроса/мир, 400 сущностей, 64D. HELD и overt DRIFT —
по 4 608 запросов и **73 728 фактических проб на политику**.
B02 OOD допустил 46/48 обычных контекстов и 0/48 overt drift.
В HELD распределено 1810 non16 действий, 189 extra proofs.

FIT observed overlap: 1 645 independently rooted pairs
(1 622 согласия, 23 разногласия), 495 aliased pairs
(486 согласий, 9 разногласий). Показатель согласия сам
по себе почти не различает происхождение и не устанавливает
истину.

### HELD

| Политика | Utility | Accuracy | Правильные proof | Ложные proof |
|---|---:|---:|---:|---:|
| Fixed 16 | 0,527973 | 74,63% | 2 248 | 21 |
| Unguarded depth | 0,555143 | 77,56% | 2 395 | 24 |
| Protected depth | 0,555078 | 77,52% | 2 395 | 24 |
| Guarded no check | 0,555187 | 77,52% | 2 395 | 24 |
| Static depth heuristic | 0,514844 | 72,94% | 2 185 | 21 |
| Exact guarded action-quota shuffle | 0,512967 | — | — | — |
| Repeat same | 0,548351 | 77,52% | 2 340 | 23 |
| Alt допускает alias | 0,538368 | 77,50% | 2 259 | 21 |
| Independent one | **0,536285** | 77,50% | 2 243 | 21 |
| Independent all | 0,531858 | 77,50% | 2 209 | 21 |
| Blind matched downgrade | **0,536285** | 77,50% | 2 243 | 21 |

Independent-one vs fixed: +0,008312, 10/12 миров лучше,
95% world bootstrap CI [0,00375; 0,01293].
**Числовой основной gate на ordinary HELD пройден:** полезность
выше fixed, абсолютное число ложных proof не выросло,
все 1 163/1 163 simple assignments и ответы идентичны fixed
(simple utility 0,791144). Но правильных proof уже меньше
fixed (2243 vs 2248); выигрыш обеспечен в том числе
верными гипотезами, не новым достоверным знанием.

Independent-all vs fixed +0,003885, CI [0,00026; 0,00777],
но **ни одного** из 189 extra-путей не удалось полностью
независимо проверить, поэтому он консервативно демотирует
все или отказывается.

### Что случилось с 189 extra proof

| Исход | Число |
|---|---:|
| Independent-one, локально подтверждённый шаг | 34 |
| Альтернативный путь совпал, но source root aliased | 16 |
| Direct уже известен missing (исходный composed) | 70 |
| Не хватило оставшихся слотов | 48 |
| Альтернатива отсутствует | 20 |
| Реальный конфликт | 1 |

Базовый none: 186 правильных, 3 неверных extra-proof.
Independent-one: 34 правильных, 0 неверных extra-proof,
151 правильная и 3 ошибочные extra-гипотезы, 1 отказ.
Repeat same успешно повторил 133/189 путей (по
происхождению они не независимы) и сохранил 2 ложных
extra-proof. Alt допускает alias сохранил 50 правильных extra
(на 16 больше), но не доказал независимость.

**Matched control решающий:** blind matched downgrade дал
ровно тот же итог полезности и ошибок во всех 12/12 мирах.
Posthoc точное математическое ожидание случайного назначения
(не selection с held labels) — 0,536101; independent
+0,000184, ожидание ложных proof 21,40 против 21.
Эффект специфического выбора проверяемого источника
не квалифицирован.

### Стоимость

Guarded none → independent-one при одинаковых 73 728 probes:
29 414→29 814 edge reads, 1 979→1 982 empty lookups,
42 335→41 932 geometric candidates, 15 689→15 873 index calls.
403 проб действительно потрачены на дополнительный
crosscheck вместо остаточной геометрии; 2 456 явных
source/lineage metadata reads отдельно. Среднее локальное
время 46,12→47,95 мкс, не включая FIT и независимую
оценку сертификата. Same probe slots ≠ equal compute/energy.
Independent-all потратил 412 проб на corroboration,
сформировал 0 полных независимых extra-proof.

### Overt DRIFT

Все 48/48 контекстов отказ OOD; 4 608/4 608 запросов,
включая 1 198 simple, получают точно fixed16.
Все guarded варианты (с corroboration и без):
utility 0,197049, 1 542 правильных и 95 ложных
proof, 0 extra checks. Никакого активного восстановления
в drift: это безопасный fallback на базу, с её ошибками.

## 3. Скрытая коррелированная ошибка: фундаментальный предел

Парные counterfactual оценки каждого HELD мира без
изменения ни одной наблюдаемой строки, source linkage,
feature, OOD score, выбранного действия или результата.
Меняется только evaluator's hidden truth: 8% swap
assignments первой primitive функции в выбранных семьях,
затем recomposition primary relation. Exact target
multiset каждого role сохраняется; все наблюдаемые
marginals сохранены **побитово**.

- В alias-correlated изменены 1 152 из 14 400 primary
  mapping rows в 36 объявленных alias families.
- В hidden-correlated изменены 3 456 из 43 200 rows
  в 108 nominally independent families: общая скрытая
  устарелость источников несмотря на разные labels.
- Истинные скрытые изменения были сгенерированы только
  после фиксации всех output signatures; генератор и
  scoring разделены от inference. По всем 12 мирах
  == observable_sha256 и == policy_output_hashes.
- Экспозиция hidden втрое больше alias (поскольку
  distinct-root families многочисленнее). Это два stress
  режима, **не** сравнительная оценка эффектов при равной
  общей частоте ошибки.

| Сценарий | Fixed utility / false proof | None | Independent one | Blind matched | Independent all |
|---|---|---|---|---|---|
| Alias-correlated | 0,465082 / 96 | 0,487283 /107 | 0,471571 /97 | 0,471571 /97 | 0,468056 /95 |
| Hidden-correlated | 0,323090 /288 | 0,337934 /310 | 0,330425 /282 | 0,331337 /280 | 0,328733 /276 |

Те же 34 "локально независимо corroborated" extra proof,
которые в обычном HELD все правильны, становятся:
- alias correlated: 32 правильных, **2 ложных**;
- hidden correlated: 28 правильных, **6 ложных**.

Другой независимый шаг не защищает весь путь, а disjoint
source labels не защищают от общего устарелого мира.
Full-all формально не сохраняет ложные extra-proof, поскольку
не квалифицирует **ни одного** extra-proof вообще.
Это отказ от assertion, а не восстановление истины.
Номинально независимая agreement калибровка и OOD
не видят ничего, что меняется в этом stress. Никакой
алгоритм, получающий те же наблюдения, не может определить,
какая из двух совместимых скрытых истин наступила без нового
различающего наблюдения.

## 4. Fresh scale (1 600 сущностей, 128D)

Seed 2027010228, 6/6/6 миров, 384 запроса/мир, по 2 304
запроса и 36 864 слотов на политику в каждой оценочной
популяции. FIT калиброван заново; это не zero-shot.

| Политика | HELD utility / false proof | Hidden-correlated utility / false proof |
|---|---|---|
| Fixed 16 | 0,511372 /12 | 0,290668 /153 |
| Guarded none | 0,538281 /12 | 0,293620 /172 |
| Independent one | 0,519488 /11 | **0,289410 /155** |
| Independent all | 0,516363 /11 | 0,290842 /150 |
| Blind matched downgrade | 0,519488 /11 | 0,292144 /152 |

Independent-one обычный +0,008116 vs fixed, 6/6 wins,
CI [0,00521; 0,01094], simple 546/546 exact;
12/87 extra локально подтверждены, full-all 0/87.
После наблюдательно-неотличимого hidden drift **5 из 12**
ранее правильных локальных extra proof ошибочны. В этом
stress independent-one уступил fixed и повысил число ложных
proof. Против точного posthoc ожидаемого random downgrade
0,291474 — Δ −0,002065, world CI [−0,00362; −0,00030].
Обычный HELD ожидаемый blind 0,519397, independent
+0,000091; столь малая разница не обосновывает дополнительный
механизм.

Все 24/24 normal contexts допущены, все 24/24 overt drift
отказ; overt drift 0,217101 /44 false proof во всех guarded
вариантах, exact fixed parity. Hidden shifts по-прежнему
сохраняют output signatures и все наблюдаемые параметры.

## 5. Практическое направление

1. **Оставить policy B02 с явным статусом результата.**
   Не превращать extra-depth вывод в факт только потому, что
   получен ещё одним чтением; гипотеза допустима и может
   быть информативна. По мере появления нового независимого
   наблюдения допускается повышение статуса. В пределах
   текущего 24-budget отдельная crosscheck политика не
   оправдана доказанным эффектом выбора источника.
2. **GOA source independence ≠ diversity of IDs.** Yellow
   source-aware query contracts должны различать lineage,
   независимое подтверждение и общий причинный источник.
   Не автоматизировать semantic truth по agreement.
3. **Изменить источник информации, а не только алгоритм:**
   дополнительное чтение новой независимой физической
   информации/источника, новый факт, независимый causal
   intervention, отслеживание времени/состояния источника.
   Не пытаться научить OOD замечать математически неразличимое.
4. Для следующего шага подобрать действительно
   multi-source dataset с независимо засвидетельствованными
   путями, budgeted **full** verification, и предварительный
   приоритет, который выбирает недостающую причинную
   область, а не рандомный decrement confidence.
5. Никакой native owner, speech/EOS, actual HKB Ultimate или
   neuromorphic verification в данной синтетической серии
   не выполнены. Не интегрировать default.

## Воспроизведение

Python 3.10+ / NumPy, CPU; B02/L1 source snapshots included.

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_router_b03.py
OPENBLAS_NUM_THREADS=1 python router_b03.py --out confirm.json
OPENBLAS_NUM_THREADS=1 python router_b03.py --side 40 --dim 128 --queries 384 \
  --fit-worlds 6 --held-worlds 6 --drift-worlds 6 --seed 2027010228 --out scale.json
python quota_expectation.py
```

5/5 тестов: truth trap FIT/inference; distinct source ID
и alias root; actual budgeted alternative/independence;
hidden truth marginal + observable identity; simple parity,
exact quotas и reproducible digest. План `PREREGISTERED.md`;
данные `confirm.json`, `scale.json`, posthoc
`quota_expectation.json`; `SHA256SUMS`.

Deterministic result digest without timing:
- confirm: `77d36bf7910518b849b0348c0bd7758265104844c890a8dd0ec5885dcf11b8a4`
- scale: `e899f3bdf87ad98030d4cd4413271ec6638fe3738ed55065a3cbb1eab7f4f1d6`

GitHub и Kaggle не изменены.
