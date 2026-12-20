# SPEECH-022 — инженерное решение

**Дата:** 2026-12-09  
**Статус:** **PARTIAL / EVENT_SELECTIVITY_NOT_RESTORED / USEFUL_FREE_RUN_NOT_DEMONSTRATED**

Свободный GPT-2 BPE декодер действительно выдал строки через единственный SLL decoder, но условное продолжение пока ненадёжно. На штатной мембранной ветви аналоговые состояния сохраняют различия, а бинарные спайковые растры насыщены. Это локализует основной коллапс в переходе от мембранного напряжения к hard spike-компаратору и объясняет, почему добавленный raster-feature кандидат не помог.

## Целостность эксперимента

- Лаборатория: reports/speech/ZIWAGO-SPEECH022_lab; исходный task ZIP сохранён и включён в evidence.
- Изолированное окружение: Python 3.14.6, reports/speech/.venvs/speech013r_py314/Scripts/python.exe.
- Исходный манифест и production pins проверены до запусков; все production pins совпали.
- Адресные тесты пакета: **5/5 PASS**. Проверки исправленного rescore tolerance: **5/5 PASS**.
- Ровно **12** защищённых модельных слотов использовано: 4 probe, 2 capture, 4 generation, 2 native-stochastic probe. Все invocation завершились с кодом 0. Повторно четыре первоначальных probe не запускались: исправленный rescorer обработал уже сохранённые сырые данные.
- RAM cap по журналам: 2.26–2.43 GB; зафиксированный пик: 1.14–1.16 GB. Лимиты и watchdog не менялись.
- В каждом terminal record: checkpoint_loaded=false, learning_calls=0. SLL.learn() и Mesh.learn() не вызывались. Production и checkpoint не менялись.

## Фактическая причинная трасса

Условия: штатный конструктор задаёт c_m=1.0, stochastic=True; для попарной проверки native запускался с stochastic=False, а два отдельные native_stochastic probe проверили включённый OU-шум. Общие dt=1.0 и refractory=2. Контрольный fast намеренно использовал лабораторный c_m=0.1, stochastic=False.

| Ветка | c_m | ticks в probe / seed | fresh events | Уникальность последнего бинарного растра на content pos 0/1 | zero-FF control |
|---|---:|---:|---:|---:|---|
| fast | 0.1 | 65 / 65 | 16/16 на каждом seed | 1/4 и 1/4 | fresh 4/4, плотность 1.0 во всех 4 случаях |
| native | 1.0 | 70 / 70 | 16/16 на каждом seed | 1/4 и 1/4 | fresh 4/4, плотности 1.0, 1.0, 1.0, 0.328125 |
| native_stochastic | 1.0 | 70 / 70 | 16/16 на каждом seed | 1/4 и 1/4 | та же последовательность плотностей, что native |

На каждом диагностическом content position входные VSA представления четырёх prompt-контекстов различались. В двух зонах также различались x_ff, ff_drive, dendritic_drive, g_ampa и g_nmda (по 4 уникальных значения из 4). g_gaba оставался одинаковым. Значит, сигнал не исчезает на маршруте VSA → FF-синапс → дендрит → проводимости.

Мембрана тоже сохраняла информацию: v_s_pre_reset имел 4 уникальных значения на 4 prompt-контекста. Но на последнем отобранном свежем событии spike_fraction=1.0 в обеих зонах, rate_d=100 для всех наблюдаемых единиц; бинарный raster становился одинаковым. На штатной ветви зафиксированные на content-позициях минимальные margins v_s_pre_reset − theta_eff были положительными (минимум около **+3.4**), средний margin составлял около **+7.2…+7.8**. В момент этого события refr_before=0; после спайка рефрактерность активировалась. Рефрактерность задерживает событие, но не блокирует выбранный spike.

Характерный пример: seed 20263500, native, prompt I read books., зона 0, первый target token. По трём физическим тикам средний margin изменился с −13.870 (refractory≈1.938, без спайка), на −1.174 (refractory≈0.969, без спайка), затем на +7.773 (refractory=0, 100% спайков). Таким образом, штатная мембрана убирает экстремум fast-конфигурации, но накопление до первого допущенного события всё равно доводит все клетки выше порога.

Нулевой контроль обнулял только x_ff, оставляя feedback, recurrent, tonic, chemistry и другие пути. При этом он всё равно давал fresh event в 4/4 target-позиций, с тремя полностью насыщенными растровыми кадрами в native. Это не доказывает, что один конкретный фоновый источник виноват, но показывает: текущий fresh-event gate сам по себе не подтверждает зависимость события от текущего FF-сенсорного сигнала.

**Первое место потери селективности:** hard-компаратор s = (v_s > theta_eff) * (refr <= 0). До него наблюдается входная и мембранная вариативность; на выходе — почти везде одинаковый растр «все активны». Ни отсутствие спайков, ни OOV, ни отсутствие событийного источника не объясняют этот результат. В raw raster-feature geometry на content-позициях только 1 уникальный вектор; train-CV raster ветка получила content_correct=0, verb_correct=0, поэтому была правильно исключена из generation arms.

## SLL и свободная BPE-генерация

native был выбран train-only сравнением на обоих seed. Из двух доступных readout arms для генерации выбран history_cv; он использует текущие временные/исторические признаки через тот же SLL.predict() и единственный проектор. Это лабораторно fitted W, не SLL.learn, не внешняя языковая голова и не production-вес.

Train leave-one-prompt-out для history_cv: **26/32** top-1 на seed 20263500 и **25/32** на seed 20263501. Teacher-forced heldout: **12/16** и **11/16**. Свободный режим намного хуже: history_cv совпал с полной целевой строкой на **1/4** heldout и **1/4** reserved prompts на каждом seed, то есть **4/16** суммарно. Все строки завершились EOS, однако EOS здесь не означает полезное содержание.

Фактические строки history_cv (получены из runtime, не восстановлены из target):

| Prompt | Ожидается | Seed 20263500 | Seed 20263501 |
|---|---|---|---|
| I read journals. | I read. | I read. | I read. |
| We read manuals. | We read. | I read. | I read. |
| I write instructions. | I write. | I read. | We write. |
| We write summaries. | We write. | I read. | I read. |
| I often read newspapers. | I read. | We write. | We write. |
| We usually read novels. | We read. | I read. | I read. |
| I sometimes write emails. | I write. | I read. | We write. |
| We often write reviews. | We write. | We write. | We write. |

Каждый span_base baseline на этих 16 свободных случаях выдал ... ([13, 13, 13, 50256]), verb-emitted **0/16**, exact **0/16**. history_cv поднял результат до **4/16 exact**, но почти всегда выбирал два шаблона, слабо отслеживая subject/verb prompt-а. Это реальный BPE output, но это пока не полезная самостоятельная генерация и не доказанное причинное использование бинарного spiking raster.

Наблюдавшиеся BPE поверхности и ID: 314 → " I", 775 → " We", 1100 → " read", 3551 → " write", 13 → ".", 50256 → EOS. Например, " I read." = [314, 1100, 13, 50256]; " We write." = [775, 3551, 13, 50256].

## Инженерное решение

1. **Не переносить raster-feature ветку в production.** Её входные растры не различают content contexts, и её train-CV не восстановил verb/content accuracy.
2. **Не менять c_m, пороги, refractory или физиологию по этим данным.** Native сравнение показывает направление эффекта, но не даёт основания для новых численных настроек.
3. **Следующий минимальный причинный эксперимент:** в disposable lab продолжить физический dwell того же токена после первого fresh event ещё через одну штатную refractory-дугу, не переинициализируя токен и не вызывая повторный SLL prediction до конца окна. Снимать на каждом тике theta_base, r_ip, ip_gain, v_s−theta_eff, refractory, синхронные зональные растры и source winners. Цель — проверить, успевает ли уже существующая quantile/intrinsic homeostasis (target 3%) превратить первый массовый volley в sparse, input-specific raster, когда разрешено закончить один и тот же временной цикл.
4. Если продолженный dwell остаётся all-on, следующий тест должен быть **одним фактором за раз** на том же состоянии: разобрать общий excitatory drive и неизменный GABA/тормозный вклад; проверить, какой уже существующий локальный E/I или threshold feedback не меняется вместе с prompt. Только после этого выбирать архитектурный фикс. Не добавлять logits и не лечить результат дополнительным декодером.

Сейчас доказано: native membrane сохраняет часть analog variation, но не восстанавливает selective binary events; SLL способен выводить короткие BPE фразы с временным laboratory readout, но свободное условное следование не воспроизводится. Поэтому результат **не является основанием для production интеграции**.

## Доказательные файлы

- Сырые tick observations: output/probe_*/cases.jsonl, output/capture_*/cases.jsonl, output/generate-*/cases.jsonl.
- Independent rescores: output/*/rescore.json; все статусы PASS.
- Точные source/runtime ledgers, hashes и resource logs: output/logs/, reports/speech/.model_slots/SPEECH-022-*.json.
- Обоснование и diff лабораторного rescore precision repair: output/repairs/repair_note.md, output/repairs/rescore022.diff.txt. Исходный source и manifest сохранены в output/repairs/rescore022.py.prepatch.txt и MANIFEST.json.prepatch.txt.
- Пять предоставленных тестов: output/session_tests.log; точечные tolerance checks: output/repairs/test_rescore_tolerance022.py.

