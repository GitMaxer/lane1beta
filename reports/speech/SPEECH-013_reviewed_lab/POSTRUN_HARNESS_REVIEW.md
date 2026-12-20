# SPEECH-013 post-run harness review

## Сбой

Единственная разрешённая model-job попытка завершилась до PyTorch и до модельной инициализации. Сохранённая трасса показывает путь:

`run_speech013.run_model_job` → `run_speech011.load_reused_s010r` → импорт `deps/s010r/run_speech010.py` → импорт соседнего `temporal_candidate` → `ModuleNotFoundError`.

В preflight `S010R_PINS` содержал только `run_speech010.py`; проверка API была AST/signature-проверкой и не импортировала runtime в чистом дочернем процессе. В `deps/s010r` отсутствовали необходимые sibling-файлы. Следовательно, preflight зелёный, но не проверил реальный bootstrap chain.

## Изолированное исправление после исчерпания job-slot

В лабораторную копию добавлены точные файлы из SPEECH-010R manifest:

| Файл | SHA-256 |
|---|---|
| `run_speech010.py` | `7ad842e2d56eb00b9fed3b6d7fea6ce673475f750d9c4e31f5da41bde6585573` |
| `speech010_runtime.py` | `81494e33b505d0015d141b87a2a617d163dd0d1ab20a53690141aae21cdc01a5` |
| `temporal_candidate.py` | `8ed1657049a44f0cf000a99096c56bf0815626ebb053d4d130e199bc92d376c1` |
| `mesh_oracle.py` | `9c3c039f293004b08eef8c5c5e2a832ebb0a25b7442a4bc4e7da2b2966b1aabb` |
| `credit_reference.py` | `4b02e2f5f6b00e7929760bc17a971965c201b4ac8c480c4c02d2b63bf25cd135` |

Runner now clears stale same-named S010R helper modules before invoking the reviewed loader. Launcher pins all five dependencies. A new isolated child-process test imports all five from `deps/s010r`, checks paths and hashes, and asserts `torch` is absent from `sys.modules`. A second test covers the internal-budget partial-return branch without an update. Current pure/mock suite: 20/20 passed.

## Что исправление не доказывает

Эти изменения сделаны после единственной попытки и не исполнялись в model-job. Slot исчерпан; повторный запуск в этой задаче запрещён. Следовательно, исправленный путь доказан только чистым импортом и mock/pure тестами. Ни parity настоящего forward, ни обновление Z/R, ни качество на held-out не измерялись.

Также исходный launcher не сохранял собственные source hashes в prelaunch ledger. Точная копия runner, которую исполняла неудачная попытка, не была сохранена; поэтому текущие хеши нельзя задним числом приписывать выполненному процессу. В архиве обе версии классифицированы: имеющиеся execution traces и текущие post-run repair sources.

## Следующая допустимая проверка

В отдельном будущем задании до выделения model-job нужно: (1) проверять все sibling pins; (2) импортировать цепочку S010R через тот же `load_reused_s010r` в дочернем процессе без PyTorch; (3) сохранять SHA всех собственных и повторно используемых исходников в ledger; (4) запускать полный pure/mock набор, включая частичный deadline path; (5) только после этого занимать новый явно разрешённый model-job. Это рекомендация для следующего задания, не начало SPEECH-014.
