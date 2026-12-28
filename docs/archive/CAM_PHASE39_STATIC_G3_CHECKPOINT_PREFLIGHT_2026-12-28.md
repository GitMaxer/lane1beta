# CAM XXXIX — статический preflight G3 без загрузки организма

**Статус:** экспериментальный явно вызываемый read-only диагностический барьер. Это не допуск G3 A–G, не загрузка master и не оценка языковой модели. По умолчанию ничего не запускается.

## Механизм

- Независимые SHA-256 checkpoint/tokenizer/runtime-source; один открытый дескриптор для хэширования и просмотра, проверка размера и identity до/после.
- Нативный несжатый torch ZIP: ограничение размера, метаданных, числа элементов; отказ при duplicate, traversal, encrypted/non-native compressed member, несовпадении offsets, overlaps. Только `torch.load(weights_only=True,map_location="cpu")` в официальном `FakeTensorMode`; ни одного retry с небезопасным pickle или расширением allowlist.
- Сверка storage extent из ZIP и `_checkpoint_offset` / `nbytes` из FakeTensor. Алиасы считаются один раз; проверка геометрии tensor view, базовой схемы, VSA, bijection словаря и readout topology; authoritative runtime topology проверяется при наличии. Несовместимая версия PyTorch / metadata format отклоняется. Это не полная проверка runtime и не защита от злонамеренного файла: использовать только доверенный файл с независимым pin.
- Планирование хоста: RAM cap min(45% total,55% available), учитывается cgroup v2; CUDA VRAM измеряется через nvidia-smi без создания CUDA-контекста. Статический storage + max(128 MiB,25% storage) — эвристический порог, не измеренный peak реставрации. Не заменяет `tools/limited_run.py`.
- Результат только `BLOCKED` либо `STATIC_READY_FOR_EXACT_NATIVE_PREFLIGHT`; всегда `G3_tested=false`, `release_permitted=false`, `full_native_validation=false`.

## Реальная проверка

CPU Torch 2.16.0, нативный крошечный организм seed17 после фактического тренировочного wave из 8 пар, сохранён реальным `save_self_contained_checkpoint`. Никакой модели внутри preflight. На 6,575,037 B файла: 1,382 tensor metadata / 825 уникальных storages / 6,119,080 B; ZIP = FakeTensorMode = независимый полный просмотр только этого маленького тестового файла. 825 storages против 1,382 tensor views: не складывать logical tensor counts. Планирование 140,336,808 B при фактическом cap 3,549,545,472 B на cloud. Raw/audit: [JSON](cam_phase39_static_preflight_2026-12-28.json).

Тесты отрицательных контролей: неверный SHA файла, исходников, tokenizer; отсутствующие pins/file; повторный ZIP member; Path в weights-only pickle без allowlist; недостаточный RAM cap; запрет перезаписи отчёта. Мастер в cloud отсутствует, CUDA недоступна, tokenizer pin не получен: `BLOCKED`. Мастер неизменён. Не утверждаем готовность G3 на GTX1660 Ti.

## Воспроизведение на доверенном хосте

```powershell
python -m ziwago.research preflight --checkpoint "<trusted-local-master.pt>" --expected-sha256 cb97c8691869af0655b144bf56e904bfb6cae78d8f8eb2213b282441d76592e0 --expected-tokenizer-sha256 "<independently verified tokenizer SHA>" --expected-source-sha256 "<reviewed exact runtime source SHA>" --device cuda --out cam-g3-static.json
```

Далее только отдельный нативный preflight с реальным ресурсным ограничением и изолированным checkpoint. Static positive не является разрешением на загрузку.

## Первичные источники

- [PyTorch serialization semantics: FakeTensorMode, checkpoint metadata and weights_only](https://docs.pytorch.org/docs/2.16/notes/serialization.html).
- [PyTorch model load memory tips: mmap, meta, assign](https://docs.pytorch.org/tutorials/recipes/recipes/module_load_state_dict_tips.html).
- [Python pickle security guidance](https://docs.python.org/3/library/pickle.html).

Regression: CPU contracts + CAM 3304 passed, 8 skipped, 15 subtests; NightLab + native generation seam 1007 passed. No G3.
