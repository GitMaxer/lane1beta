# ZIWAGO — NIGHT BIGBUNDLE (2026-12-08)

**Локальному агенту Codex: автономная исследовательская сессия до 10 часов.**

Цель — утром иметь готовые кандидаты и решающие измерения для перехода от нейронного предсказания к языковой генерации, затем к обучению на наблюдаемом потоке. Не перепроверять бессмысленно прежние доказательства. Не интегрировать в production ночью.

Сначала прочитай `AGENTS.md`, `NIGHT_PLAN.md` и `INTEGRATION_MAP.md`. В `lab/` находится готовый изолированный runtime, launcher, математический код, четырёхкадровый readout, центрирование, онлайн-пластичность Z, свободная генерация с сохранением состояния Mesh, rescore, журнал событий и план восьми защищённых задач. `reference/` — проверенные источники и архивные данные, `review/` — результаты архитектора (NumPy/mock, не настоящие новые runtime). Не извлекать вложенный S019R пакет поверх существующих лабораторий.

## Запуск (PowerShell, из корня Ziwago18)

Распакуй содержимое данного ZIP в новый каталог `reports/speech/ZIWAGO-NIGHT-20261208_lab` (не создавать вложенный дубликат каталога). Используй существующий venv. Не перезаписывай старые лаборатории.

```powershell
$root = (Get-Location).Path
$py = Join-Path $root 'reports/speech/.venvs/speech013r_py314/Scripts/python.exe'
$lab = Join-Path $root 'reports/speech/ZIWAGO-NIGHT-20261208_lab'
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
& $py -I -B (Join-Path $lab 'lab/verify_bundle.py')
& $py -I -B (Join-Path $lab 'lab/test_night.py')
New-Item -ItemType Directory -Force (Join-Path $lab 'output') | Out-Null
& $py -I -B (Join-Path $lab 'lab/mock_night.py') --report (Join-Path $lab 'output/mock_once.json')
& $py -I -B (Join-Path $lab 'lab/night_launch.py') --root $root --preflight-only
& $py -I -B (Join-Path $lab 'lab/night_launch.py') --root $root --all
```

Проверяй `$LASTEXITCODE` после каждого шага. При провале не переходи слепо к следующему. После исправления конкретной инфраструктурной причины продолжай незанятые слоты. `--all` прекращается при первой блокировке, следующая явная команда `--all` пропустит уже использованные слоты. Не повторяй научно завершённый эксперимент. При необходимости используй два заранее ограниченных резервных слота только по правилам AGENTS. Утром:

```powershell
& $py -I -B (Join-Path $lab 'lab/build_morning.py') --root $root --output-zip (Join-Path $root 'reports/speech/ZIWAGO_NIGHT_evidence.zip')
```

Перед упаковкой сохрани собственное `output/MORNING_DECISION.md` с выводами, точными изменениями и предложением утреннего эксперимента. `build_morning` создаёт автоматическую таблицу, не подменяет инженерный анализ. Архив evidence не должен содержать виртуальное окружение, production checkpoint, приватные данные или файлы вне лаборатории. Лабораторные NPZ — маленькие экспериментальные матрицы, не checkpoint организма.
