# SPEECH-013R — отчёт preflight

**Статус:** `BLOCKED_PREFLIGHT_ISOLATED_SITE_PACKAGES_MISSING / NO_MODEL_JOB`  
**Дата:** 2026-12-08 (Europe/Kyiv)  
**Model-job attempts:** 0 из 1

## Результат

Новая лаборатория распакована отдельно в `SPEECH-013R_reviewed_lab`; прежняя SPEECH-013 лаборатория не использовалась и не изменялась. Предписанный launcher вызван без изменения исходников:

```powershell
python .\launch_speech013.py --project-root "C:\Users\yarma\Desktop\Ziwago18" --preflight-only
```

Launcher дошёл до общего bootstrap в изолированном дочернем Python и завершился с кодом 1. В режиме `-I` импорт `run_speech013.py` завершился ошибкой `ModuleNotFoundError: No module named 'numpy'`. Согласно `SPEECH_013R_CODEX.md`, при невозможности разрешить зависимости в изолированном режиме нужно остановиться и не обходить import gate. Поэтому model-job не запускался, повторный preflight не предпринимался.

## Что успело пройти

До bootstrap launcher проверил манифест repair-пакета, исходный SPEECH-013 task ZIP и его hash, SHA-pinned зависимости S011/S012/S010R, source pins production, Windows limiter, API-контракт S012/SLL, компиляцию файлов и статический unresolved-name check. Результат статического check сохранён в `output/static_unresolved_names.log`.

Bootstrap failure произошёл до запуска предусмотренных launcher-ом 27 тестов и до проверки доступного RAM cap. `REVIEW_TESTS.log` содержит переданный архитектором отчёт 27/27, но это внешний артефакт: в этой попытке тесты launcher-ом не выполнялись.

## Экспериментальные результаты

Научный прогон не начинался. Все комбинации `Frozen`, `R_geometry`, `Z_geometry`, `joint_CE`, `joint_geometry` для seed 20261900 и 20261901 имеют статус `NOT_RUN`. Forward, обновления Z/R, baseline parity, held-out NLL/top-1 и runtime-пиковая память не измерены. Предварительные NumPy результаты из задания включены в пакет как исходные данные, но не подтверждены этим запуском.

## Сохранность и ограничения

- `output/launch_ledger.json` отсутствует и `output/model_job_01` не создан: слот не потреблён.
- Checkpoint не загружался, полный организм не создавался.
- Production, физиология, event gates и правила пластичности не изменялись.
- Экспериментальный протокол и предоставленные runner/launcher оставлены без изменений.
- SPEECH-014 не начинался.

Полный traceback, команда и код возврата находятся в `output/preflight_command.log`; структурированный статус — в `output/preflight_attempt.json`. Архив включает входной пакет, новую лабораторию и SHA-256 manifest.
