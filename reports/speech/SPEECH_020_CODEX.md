# SPEECH-020 — решающий перенос временного readout на реальный языковой маршрут

## Цель и решение

Ночная сессия принята: восемь завершённых защищённых запусков, без production-изменений. В capacity (фактически 4 класса, не 10) все кадры улучшили frozen readout. В ночном warm W-only на обеих конфигурациях все 18 test argmax стали точкой; около 89.6%/87.4% энергии шагов W вдоль общего train-направления. Архивный NumPy-replay воспроизводит W с ошибкой <6e-7. Contrast-only кандидат сохраняет прежнюю точность в этом ретроспективном анализе, но не является выбранным learner; никакого обучения на новом этапе.

В production уже читаются все кадры одного `IntegratedOrganism.present` dwell. Поэтому сравнивать production с последним кадром было бы неправильным. Проверить перенос эффекта МЕЖТОКЕННОГО окна, отдельно от пластичности и архитектуры Mesh. Сначала выяснить фактическую длину dwell, сколько примеров реально используют старые кадры и есть ли свежий зональный event. Если дополнительная история ничего не меняет или физиология не даёт событий, не изобретать новый learner — сообщить, что ограничивает путь.

## Реализация и граница применимости

`fixture020.py` — уменьшенная 2×32, 64 input, реальная production реализация MoE/IntegratedOrganism/SLL, основанная на ранее работающем `tiny_core` из `tests/test_v19_spiking_language.py`; deterministic membrane config c_m=.1 и stochastic=False — как в старой фикстуре. Реальный проектный BPE и CompositionalVSABPEEncoder (замена прежней синтетической кодировки). Используются реальные методы Flat `_prepare_language_query` и `_language_token_distribution`; TDR off и hippo_pool ablation как в ранее проверенных малых тестах, пустые обученные CA3/BA44/другие readout, ограниченный train-derived decoder vocabulary. Не вызывать полный Flat __init__ (прежняя оценка ~3.97 GB), `OrganismCore.generate_response` или загрузку checkpoint. Это **уменьшенный production-method route**, не полный организм; вывод о полном масштабном production недопустим. Внешний greedy driver использует только production distribution, свежий event и EOS, без post-logit эвристик, beam=1. Никаких внешних моделей, N-грамм, готового ответа или целевого token mask.

`window020.py`: новая history-fill политика вместо слепого truncation последних 4: если current dwell длины d<4, добавить не более 4-d последних реальных кадров предыдущих decoder dwells; если d>=4, оставить весь current dwell. Не включать prompt preparation frames. Первое предсказание должно совпадать с dwell-only по представлению. При текущем eventless шаге использовать только текущий dwell, запрещать token commit; старый event не считается новым. Изоляция prompt, monotonic ticks, атомарное добавление. Буфер не сохраняет eligibility/chemistry и не используется в learn; его lifetime ограничен одним prompt/greedy branch, не заявлять beam support. Не подгонять физиологию или dwell к желаемому эффекту.

`runtime020.py`: в каждой teacher-forced последовательности внутри существующего evaluation_context одна настоящая физическая траектория. Существующий SLL.predict на dwell, отдельный SLL с теми же E/T/W на history-fill. Сохранить activity/source каждого текущего физического кадра, exact IDs, history IDs, feature/logits обеих ветвей, input prefix, свежесть, phase/ATP. Измерить readout только после захвата: train-only ridge λ=.1 на eventful TRAIN, требовать support каждого train vocabulary token. Для оценки: dwell+dwell head, window+та же dwell head, window+собственная train head. Общая голова проверяет непосредственный перенос, собственная — наличие читаемой информации. При отсутствии fresh train support остановить научную ветвь с DIAGNOSTIC_COMPLETE, сохранить физиологию. NLL условна на eventful support, точность безусловна; не имитировать отсутствующий event. Test/Reserve цели не поступают в `_prepare_language_query`, `_language_token_distribution` или SLL.predict; teacher-forcing добавляет наблюдаемый токен после predict, free-run — только предсказанный. План/labels доступны scorer/runner, это не ослеплённое исследование.

`protocol020.py`: 8 train, 4 held-out, 4 reserve коротких английских BPE-фраз; четыре типа ответа (субъект × действие), непересекающиеся объекты; все целевые формы train-supported. English выбран для короткого стабильного GPT-2 BPE, 6-token max. Это маленькая естественно-текстовая extraction/rephrasing задача, не проверка открытого диалога или нового семантического семейства. Не менять corpus после результатов. Точный tokenizer assets hash и token IDs записать до модели. Никакой адаптации по held-out. Отдельно оценить пары по одинаковым префиксам между свободными генерациями с общей W, чтобы не путать readout эффект с изменившейся физикой при расхождении префиксов.

`rescore020.py` независимо строит признаки из actual activity/source + E/T, train-only W, NLL/top1, валидирует real prefixes/stop/EOS и generation exact; записывает common-prefix physical parity. `readout_update.py` — **неиспользуемый здесь** W-only кандидат ΔW=η(I−uuᵀ)f(y−p)ᵀ, u=train mean/||mean||. Он сохраняет проекцию W на u, но не гарантирует сохранность каждого ответа. Его нельзя распространять на Mesh.learn или использовать как самостоятельный критерий улучшения. Сопоставление архивных шагов не matched-budget и не повторный free-run.

## Разрешение и порядок

До запуска проверить CRC/manifest, 9 адресных тестов `python -I -B test020.py`; импорт/API/AST проверить по pins без инициализации модели. Preflight обязан пройти exact argv through pinned Windows limiter (`--validate-only`, тот же prepare), без Torch, глобального marker и model output. Это не гарантия фактической инициализации; если требуется локальный repair harness до первого model invocation, документировать точный diff и обновить manifest/source hashes, не менять науку. Не повторять все исторические 156 тестов, если не затрагиваются их модули. Использовать текущую изолированную SPEECH-013R Python 3.14.6. Никаких установок/глобальных изменений. Проверить, что другие model-job не выполняются.

Новые слоты S020 (не ночные R1/R2): **два основных capture seed 20263500,20263501**, и **два условных generate на тех же seed**. Последовательно. Ресурсы 55% total/40% available RAM, minimum cap 2e9 bytes; CPU 40%, один thread; CUDA hidden, actual cuda_initialized=false; watchdog 120s, internal 100s. Любой фактический model invocation расходует глобальный slot, даже до Torch. Не удалять marker, не повторять, не менять output для обхода. Никакой другой модельный запуск не разрешён. Если ресурсы блокируют до slot, разрешён повтор preflight после восстановления RAM. Если fixture не работает или истёк deadline, сохранить частичные данные, не заменять реальный forward mock-ом.

PowerShell из каталога нового lab (корень проекта уточнить из текущего расположения):

```powershell
$root='C:\Users\yarma\Desktop\Ziwago18'
$py="$root\reports\speech\.venvs\speech013r_py314\Scripts\python.exe"
& $py -I -B test020.py
& $py -I -B launch020.py --root $root --kind capture --seed 20263500 --preflight-only
& $py -I -B launch020.py --root $root --kind capture --seed 20263500
& $py -I -B launch020.py --root $root --kind capture --seed 20263501
```

Проверить оба rescore.json. Только если оба capture COMPLETE, fresh train support всех target, действительно использована история на обоих seed и хотя бы один held-out/reserve comparison показывает полезный прирост top-1 (или отчётливо изменённые правильные/ошибочные решения, которые необходимо понять в free-run), провести два условных generate. При отсутствии истории/событий или отсутствии содержательного сигнала — закончить с причинным объяснением, не расходовать generate. Launcher блокирует generate при неполном capture/rescore, head hash mismatch, history_used=0; окончательная оценка полезности — инженерное решение агента по сохранённой информации.

```powershell
& $py -I -B launch020.py --root $root --kind generate --seed 20263500
& $py -I -B launch020.py --root $root --kind generate --seed 20263501
```

В generate сравнить 3 arms в том же порядке и одинаковых начальных конфигурациях; использовать локальные диагностические heads.npz, не working checkpoint. Никакого SLL.learn/Mesh.learn, Z, VJP, centering, self-training, replay. Сохранить actual text и token IDs, stopped eventless vs EOS vs limit, не заменять генерацию teacher-forced точностью. Если внутренняя deadline остановила ветвь — partial, не повторять. Не обещать точное время или полный результат заранее.

## Утренний/следующий handoff

Один `SPEECH-020_evidence.zip` с исходным пакетом, source copies/pins, preflight, raw JSONL/NPZ, plan/tokenizer hashes, slot markers/ledger, resource logs, rescore, коротким отчётом:
- Сколько current dwell тиков, сколько history_used, сколько событий и где затухание; common-prefix activity/source parity.
- Dwell-only vs window common W vs own W: top-1, common-support NLL, lost/gained IDs, генерация/EOS/abstentions, конкретные примеры.
- Какое решение переносится в следующий шаг: frozen history-fill candidate, либо недостаток актуальных событий, либо readout bottleneck. Не объявлять новый gate PASS достаточным основанием для production.
- Если окно улучшает собственную читаемость, но общая W/генерация не улучшается, нужна отдельная readout adaptation; contrast-only проверять отдельно на actual archived features и затем native W-only (без изменения старых eligibility). Если обе головы/генерация выигрывают, подготовить минимальный opt-in production diff и отдельный causal credit contract, но НЕ применять его.
- Никаких новых научных слотов/этапов, production изменений и полного checkpoint без следующего решения архитектора.

Локальная проверка архитектора: NumPy-only аудит восьми ночных записей, counterfactual W replay, 9 адресных тестов (включая mock границу Route.run и capture+rescore), статическая компиляция. Windows, actual tokenizer assets, живой fixture020, full generation harness и limiter ещё не запущены; не выдавать тестовую заглушку за результат модели.
