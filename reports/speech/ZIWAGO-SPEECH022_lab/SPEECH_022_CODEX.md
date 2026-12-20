# SPEECH-022 — восстановление селективности, затем свободная BPE-генерация

## Решение архитектора

S021 восстановил fresh-event support на seed 20263501 через существующий bounded recovery (4/16→16/16, 44 физические ticks), но все реальные eventful binary rasters одинаковы и насыщены (100%). В правильном gold prefix глаголы не top-1. В архивных 64 capture steps входы VSA различаются: по 16 уникальных unit vectors на позицию, diameter 1.091–1.564, а span feature diameter 0.0294–0.0488. Не объявлять различие норм разных пространств количественной потерей информации. Первый измеренный коллапс — binary raster, upstream еще неизвестен.

Важный конфаунд: fixture020.py намеренно устанавливала c_m=0.1, stochastic=False. Конструктор MoE использует USNeuronCfg() (в старой архивной config.py default c_m=1.0; текущие реальные значения снять при запуске). Для exact-step сомы коэффициент сохранения старого V равен exp(-dt*g_tot/c_m). При базовом g_tot=0.35 и dt=1 это 0.0302 при c_m=0.1 против 0.7047 при c_m=1.0. Это гипотеза о насыщении fixture, не диагноз production. Сначала сравнить fast fixture и собственные параметры штатного конструктора. Не подбирать пороги, refractory, гейты или химические константы. Production не изменять.

Архивный train-only leave-one-prompt-out анализ ridge: .1 → 1e-5 на history/span восстановил часть verb top-1, но W L2 вырос примерно с 1.29/2.63 до 335/350. CV verb-correct остался 0/8. Не выбирать такой readout для production. Это свидетельство слабого доступного сигнала, а не устранение причины. Полный audit021.json и audit021.py включены.

## Цель

1. Найти первый фактический этап collapse: VSA x_ff, FF drive, dendrite drive, AMPA/NMDA/GABA, comparator Vpre−theta_eff, raster, final source, SLL. Не останавливаться на очередном PASS.
2. Восстановить содержательно различающиеся реальные паттерны, сначала вернув штатную мембрану только в disposable fixture. Если raw raster различим — проверить прямую временную raster-feature ветвь через тот же единственный SLL.predict/projector, не менять Mesh.
3. Если содержательный сигнал существует — зафиксировать train-only readout и немедленно перейти к свободной BPE генерации на новых контекстах, без подстановки ожидаемого продолжения.

## Готовая реализация

- fixture020.py: `profile=fast` (старые .1/False), `native` (не изменяет C_m конструктора, только OU noise OFF для парности), `native_stochastic` (оба параметра штатные). Все 2×32, без полного Flat ctor/checkpoint. Отдельно записать actual constructor_cfg/active_cfg. Оба исходных seeds 20263500/20263501 сохраняются для причинного сравнения, не называются новыми независимыми seed.
- route022.py: тот же verified reduced Flat/Integrated/MoE/SLL/BPE/VSA маршрут; hooks внутри реальной evaluation_context; наблюдения только на физических тиках. Сохраняет весь token span и history, не изменяет текущий fresh gate. Восстановление — одинаковый recovery16 cap, exit on first fresh event, без повторного token onset. Не утверждать что потрачено 16 окон: измерить фактические.
- probe022.py: x_ff/x_fb/applied_x_ff, w_ff.drive, dendrite.step, реальные conductance args, V_s before и pre-reset, theta_eff, refractory before/after, spikes, rates, currents. Сверка raw spike с frame и hard comparator. Negative control zero x_ff на одном фиксированном train prompt, включая preparation; остальные источники (routing, recurrent, tonic, chemistry) остаются, поэтому это НЕ вся система с нулевым стимулом. Никаких synthetic spikes. Контроль не входит в fit.
- raster candidate: реальные 2×32 spikes каждого тика текущего span; 4 adaptive bins, 64 actual channels в первых 64 из 128 slots каждой bin, остальные нули; L2-normalized direction + 4 rate scalars. Отдельный fresh final-source gate обязателен. Используется настоящий SLL.predict с временной подменой cortical_features, а не дополнительная голова поверх чужих logits. Это lab forward-only, никаких старых eligibility/learn. Если на content positions нет различающихся selected rasters, raster не eligible к выбору генерационной ветви.
- protocol022.py: train-only leave-one-prompt-out выбор lambda из фиксированных .1,.01,.001,.0001,.00001; метрики content/verb/top1/NLL, W norm. Выбор профиля только по четырем train prompts, полная поддержка 6 target IDs обязательна. Предпочтение полному fresh coverage, затем CV content/top1, затем native при равенстве. Сохранять все варианты; W может быть большой, это диагностика, не learner или безопасный deployment. CV не получает held-out/reserved. Generation arms: span lambda=.1 и лучший train-CV head (если отличен), дополнительно raster только при реальной raster diversity и достаточном CV сравнении. Generation gate: хотя бы один train verb top1 в выбранной ветви. Не подменять отсутствие результата нулями.
- Corpus: неизменные 8 train из S020/S021; 4 новые held-out prompts с новыми объектами; 4 reserved prompts с дополнительным наречием и другими объектами (часть слов встречалась в прошлых экспериментах, новые комбинации, не глобально нетронутый языковой корпус). Все targets настоящий GPT-2 BPE проектного tokenizer. Это extraction microtask, не открытый диалог.
- runtime022.py и rescore022.py: работающий probe → capture → free generation; сверка полного physical provenance и W/logits. Raw logits и ответы сохраняются, EOS только собственный predicted token. Если одна ветвь не прошла, сохранять частичный результат и продолжать другую.

## Разрешение на запуски

Ровно эти новые последовательные слоты: 4 probe (fast/native ×2 seeds), до 2 capture (один на seed, profile автоматически выбран), до 4 generation (heldout/reserved ×2 seeds), до 2 native_stochastic probe после генерации если native выбран. Итого максимум 12 protected model invocations. Каждый зарезервированный marker израсходован независимо от стадии остановки. Не использовать старые резервные слоты, не удалять markers, не менять seed для обхода. Никаких параллельных model jobs. Не передавать .1 profile как production defaults. Не изменять thresholds/refractory/chemistry/gates, W/E/T/Z/R в forward; train-only W записывается только в отдельной disposable generation-ветви, не является SLL.learn. Существующий CPU-only Windows limiter (55% total, 40% available, 40% CPU, cap>=2e9, watchdog 120s, internal 100s), прежний venv, CUDA_VISIBLE_DEVICES=-1, 1 Torch thread. При resource failure остановить соответствующий запуск без слота; никаких ослаблений. При timeout сохранять PARTIAL и не повторять.

## Выполнение

Распаковать в новый `reports/speech/ZIWAGO-SPEECH022_lab`. Сохранить исходный ZIP. Проверить manifest. Использовать текущую Windows venv `reports/speech/.venvs/speech013r_py314/Scripts/python.exe`. `run_session022.py --root <project>` вызывает 5 адресных тестов и управляет всей матрицей автоматически; каждый launcher сам проходит exact protected argv dry-validation, проверяет source pins/resources и резервирует marker. Никаких 156 исторических тестов. При необходимости можно запускать launch022.py вручную с `--kind probe --seed 20263500 --profile fast` / `native`, затем `--kind capture --seed ...` без profile, затем `--kind generate-heldout` и `generate-reserved`. Не обходить selection/rescore. Допускается устранить доказанный preflight defect до занятия слота, сохранить patch/provenance; после занятия слота тот job повторно не запускать. Не изменять научные параметры ради PASS.

PowerShell (из lab, $root — абсолютный project root):
```
$py = Join-Path $root 'reports/speech/.venvs/speech013r_py314/Scripts/python.exe'
& $py -I -B run_session022.py --root $root
```

Содержание результата важнее количества тестов. Для каждого seed/profile указать события на позициях, токены support, физический cost, distribution of margin Vpre−theta_eff, refractory, уникальность raster, upstream geometry и нулевой afferent контроль. Указать, изменил ли native C_m насыщение и сколько useful signal дошло до SLL. Если probe native не дает support, использовать данные для следующей причинной интервенции, а не изменять несколько механизмов сразу. Если генерация пошла — показать реальные строки и точные BPE IDs, не только NLL; если нет — указать конкретный оставшийся барьер и минимальный implementation candidate. Если условный этап заблокирован, не тратить его слот. Прямой raster mode только если поддержан диагностикой, не production. Ledger для обучения пока не подключать: нужны полезный forward и согласованный credit.

Собрать DECISION.md с коротким инженерным решением, raw cases/contract/rescore, provenance и глобальные markers. `build_evidence022.py --root $root --task <original_zip> --output <new_evidence_zip>` создает evidence с SHA manifest. Не включать checkpoint, окружение, чужие stage markers. Production не менять. Ночную сессию нового дня не начинать в рамках этого задания.

## Проверки архитектора и границы

CRC/SHA всех 229 evidence entries S021 подтверждены, реальный capture архив пересчитан. Новый runtime и весь управляющий путь probe/capture/generation обоих split прошли пять Torch-free тестов на mock-backend, включая реальные функции захвата upstream, восстановление feature и score. Это не запуск PyTorch, не измерение штатной мембраны. На Windows реальные hooks, текущая config и tokenizer assets должны подтвердиться. Если native profile не проходит до deadline, это ограничение данной reduced fixture/бюджета, не доказательство отсутствия spiking selectivity.
