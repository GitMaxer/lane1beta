# Ziwago

**Единый трассируемый спайковый цифровой организм (`Mode A GPU ≡ Mode B Live`)** — исследовательский проект непрерывного обучения, где физика состояния (`ATP`, `Ado`, `ACh`, `NE`, `DA`, `5-HT`) причинно управляет восприятием, классификацией, обучением и сном (`NREM/SWR → SWS → REM`) без обёрток над LLM и без «мешка слов».

## Каноническая документация (ровно 5 `.md`-файлов)

1. `README.md` — вход в проект и быстрый старт (этот файл).
2. [AGENTS.md](AGENTS.md) — правила работы, лимиты `tools/limited_run.py`, анти-театральный контракт.
3. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — архитектура Единого спайкового коннектома и причинной химии.
4. [docs/PROTOCOLS.md](docs/PROTOCOLS.md) — единые протоколы данных, метрик, тестов и формата снимков.
5. [docs/STATUS.md](docs/STATUS.md) — актуальный журнал измерений, дословные ответы и честные ограничения.

Старые документы и скрипты перенесены в `docs/archive/` и `archive/legacy_root/` ([CLEANUP_MANIFEST_2026-12-21.csv](docs/archive/CLEANUP_MANIFEST_2026-12-21.csv)).

## Текущие результаты (`2026-12-21`)

* **Скорость и память (GTX 1660 Ti, BF16 AMP, `fused AdamW`):**
  * `enru16k_large_v3.pt` (**6 зон**, `d_model=512`, `32.81M`, свой BPE `16 384`, `seq_len=256`, `bs=8`): **`7 613 tok/s`**, снимок **`125.4 МБ`**, пик VRAM **`2 344 МБ`**;
  * `enru16k_v2.pt` (4 зоны, `d_model=384`, `14.87M`, `enru_16k`): **`10 371 tok/s`**, снимок **`56.87 МБ`**, пик VRAM **`835 МБ`**;
  * `ts_base_en.pt` (4 зоны, `27.94M`, GPT-2 BPE `50 257`): **`7 890 tok/s`**, снимок **`106.62 МБ`**.
* **Связная английская речь (`ts_base_en.pt`, `TinyStoriesV2 EN`, `3.69M` токенов):** `val_ppl` **`56 213` → `17.915`** (`top1 = 41.13%`, `top5 = 67.02%`), `no_event_steps = 0`.
  > `Once upon a time, there was a little girl named Mia. She loved to play in the park with her mom.\nOne day, Lily's mom saw him and said "I want the cake. It is nice for my friend." Tim was not scared anymore. He wanted to help his friends too.\nTim`
* **Двуязычный 6-зонный коннектом EN+RU (`enru16k_large_v3.pt`, `39.32M` токенов на чистом `enru16k_clean_v3` без консулов/биографий):**
  * собственный токенизатор `runs/tokenizers/enru_16k` выровнял компрессию (**`11` токенов EN ↔ `11` токенов RU** вместо `34` байт-токенов в GPT-2);
  * **`val_nll = 4.1336`**, **`val_ppl = 62.402`** (`18 401 → 152.76 → 90.89 → 68.90 → 62.40`), **`val_top1 = 28.40%`**, **`val_top5 = 49.49%`**;
  * всплески `grad_norm` устранены (`1 091.4 → ≤45.15`, `float32 F.normalize`), римские консулы полностью исчезли, все RU Q&A завершаются по `eos`;
  * **RU проза (`enru16k_large_v3.pt`):** `В классе было тихо.\n\nНачал посмотрел на неё. Его плечи немного опустились. Анна и медленно разносилось в руки. Её голос был мягким.`
  * **живое русское обучение без BPTT + сон:** `BEFORE ("Что такое вода?")` → `В контексте искусственного интеллекта...` → **`AFTER_SLEEP`: `Вода — это прозрачная жидкость без цвета, вкуса и запаха.`** (`eos`; посторонний `"Что такое огонь?"` не задет).
  *(Честный минус: без живого эпизода фактологическая точность RU на коротких вопросах всё ещё отсутствует — `39.3M` токенов лишь ~`6%` от оптимума Chinchilla для `32.8M` модели.)*
* **Причинная кривая Йеркса–Додсона (LC-NE) на `32 768` валидационных токенах (`enru16k_large_v3.pt`):** `val_ppl` проходит минимум при **`NE = 1.0`** (`67.26 [NE=0.0] → 65.15 [0.3] →` **`63.54 [1.0]`** `→ 65.24 [1.8]`) при монотонном снижении расхода спайков (`0.1685 → 0.1292 → 0.1071`, **`-16.5%`** спайков на `NE=1.0`).
* **Селективный сон `SWS + SWR` превосходит `wake_only` (50 фактов + 30 overlap + 30 independent noise):**
  * на `enru16k_large_v3.pt`: `wake_only` `32/50` (`nll=1.140`, `leaks=9`) → `selective_sws` `39/50` (`nll=0.514`, **`leaks=1`**, **`indep_leaks=0/15`**, **`dg_pruned=22`**, **`story_nll 1.388 → 1.320`**);
  * на `enru16k_large_chat.pt`: `wake_only` `40/50` (`nll=0.527`, `leaks=10`) → **`selective_sws` `45/50` (`90%`, `nll=0.088`, `leaks=1`, `indep_leaks=0/15`, `dg_pruned=15`)**;
  * на `ts_base_en.pt`: `wake_only` `13/50` (`nll=3.898`, `leaks=16`) → `selective_sws` `15/50` (`nll=2.006`, `leaks=0`).
* **5 анти-театральных проверок (`all_passed: true`):** `Mode A ≡ Mode B` (`max_abs_diff = 4.77e-6`), `NE` сжимает `rate 0.108 → 0.069` и **`ent 2.825 → 1.505`**, `ATP/Ado 0.098 → 0.0004`, `5-HT 8 → 10` тиков, абляция спайков `kl = 5.196`, разделение ролей (`cos_h = 0.980`, `" Alice."` / `" Bob."`), локальная пластичность без BPTT (`A: 9.25 → 0.0115`). Подробности — в [docs/STATUS.md](docs/STATUS.md).

## Быстрый старт (`python -m ziwago`)

Тяжёлые запуски на Windows выполняйте через `tools/limited_run.py`:

```powershell
# 0. Обучить свой двуязычный EN+RU BPE-словарь (без внешних LLM-библиотек)
python tools/limited_run.py --ram-pct 45 --cpu-pct 60 --log runs/tok.log -- `
  python -m ziwago train-tokenizer --out runs/tokenizers/enru_16k --vocab-size 16384 --ru-repeat 3

# 1. Подготовка бинарных uint16 шардов (enru_balanced / tinystories / oasst2_full_ru / dolly)
python tools/limited_run.py --ram-pct 45 --cpu-pct 60 --log runs/prep.log -- `
  python -m ziwago prepare --corpus enru_balanced --tokenizer-dir runs/tokenizers/enru_16k --out runs/connectome_data/enru16k_balanced

# 2. Формирование коннектома на GPU (Mode A, BF16 на Turing/1660 Ti)
python tools/limited_run.py --ram-pct 55 --ram-free-pct 75 --cpu-pct 60 --log runs/pretrain.log -- `
  python -m ziwago pretrain --data runs/connectome_data/enru16k_balanced --out runs/connectome/enru16k_base.pt --preset base --steps 1600 --batch-size 8 --grad-accum 3

# 3. Анти-театральные пробы и стресс-тест сна на 50+ фактах
python -m ziwago probe --checkpoint runs/connectome/enru16k_base.pt --tokenizer-dir runs/tokenizers/enru_16k
python -m ziwago sleep-bench --checkpoint runs/connectome/enru16k_base.pt --tokenizer-dir runs/tokenizers/enru_16k --facts 50 --noise 30

# 4. Живой диалог, обучение факту без BPTT и инспекция графа
python -m ziwago chat --checkpoint runs/connectome/enru16k_base.pt --tokenizer-dir runs/tokenizers/enru_16k --prompt "Once upon a time"
python -m ziwago live --checkpoint runs/connectome/enru16k_base.pt --tokenizer-dir runs/tokenizers/enru_16k --fact " red vials." --question "Which vials does protocol X use?" --sleep
python -m ziwago inspect --checkpoint runs/connectome/enru16k_base.pt
```

## Тесты

```powershell
python tools/limited_run.py --ram-pct 45 --ram-free-pct 55 --cpu-pct 50 --log runs/pytest.log -- `
  python -m pytest tests/test_connectome.py tests/test_v19_spiking_language.py tests/test_v20_integration.py -q
```

Актуальный статус: **`72 passed, 30 subtests passed`** (`61` v19/v20 + `11` connectome).
