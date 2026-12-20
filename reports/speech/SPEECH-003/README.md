# SPEECH-003 evidence

Архив содержит причинную трассировку первой decoder-position, проверку физического шага/refractory/calcium, dwell continuation, исправленный matched-target leakage control, результаты trace on/off parity и исходные SPEECH-002 данные для метрик.

## Итог

Tiny fixture показывает следующее: первый спайк происходит во время query-sequence preparation, запускает refractory=2 и поднимает Ca²⁺. На первом Mesh decoder tick все 64 нейрона supra-threshold, но refractory=1 в момент сравнения блокирует все клетки. Dwell останавливается после одного тика с value=0; следующий естественный тик при том же mesh-входе даёт 64 спайка и валидный Mesh event. Остаточный Ca≈0.995 объясняется экспоненциальным спадом от prep spike. Это локальный диагноз для tiny fixture; полный checkpoint не загружался.

Единственный следующий проверяемый кандидат: ограниченное продолжение Adaptive Dwell на один физический тик, только если первый blocker — refractory-after-supra и metabolic gate открыт. В SPEECH-003 production fix не внедрялся.

Общий статус PARTIAL. Подробности и ограничения — в REPORT.md.

## Структура

- task/: SPEECH-003 request и копия SPEECH_MASTER_PLAN.
- diagnostic/: диагностический runner, исправления leakage/parity harness, команды и результаты проверок.
- evidence/: полные JSON/JSONL трассы и сводки SPEECH-003.
- prior/SPEECH-002/: исходные held-out/train метрики, tiny trainability fixture/data и прежние ресурсные данные.
- manifest.json: git HEAD, рабочее дерево и SHA-256 исходных файлов и приложенных данных.
- SPEECH-003_evidence.zip: не содержит checkpoint и полных runtime snapshots.

## Воспроизведение

Из корня репозитория запустить команды из commands.txt. Model run был ограничен tools/limited_run.py; параметры и peak указаны в resources.log. run_diagnostics.py создаёт все основные JSON/JSONL диагностические артефакты. validate_evidence.py проверяет инварианты готового evidence набора без загрузки модели.

Свежая fixture детерминирована указанными seeds и предназначена для диагностики цепочки, а не оценки качества языка. Tiny leakage-control arms выполняют локальное обучение только в памяти; обновления не сохраняются.
