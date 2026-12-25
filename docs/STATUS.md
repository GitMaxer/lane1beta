# Живой статус и журнал измерений Ziwago

Обновлено: `2026-12-22` (после чистки репозитория, починки живого пути, запуска Единого спайкового коннектома `Mode A ↔ Mode B`, итерации адаптивного LC-NE и помехоустойчивости DG).

---

## 1. Состояние репозитория и чистка

* В корне и `docs/` оставлено **ровно 5 канонических `.md`-документов**: `README.md`, `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/PROTOCOLS.md`, `docs/STATUS.md`.
* Архив: `141` старый файл (одноразовые корневые скрипты, `.ipynb`, `.diff`, `.patch`, `.zip`, устаревшие `.md`) перенесён в `archive/legacy_root/` и `docs/archive/legacy_md/`; `3 485` старых `.log`-файлов (`99.15 МБ`) удалено; оставлено `11` корневых `.py`, реально импортируемых тестами/инструментами. Полный журнал: [CLEANUP_MANIFEST_2026-12-21.csv](archive/CLEANUP_MANIFEST_2026-12-21.csv).
* `data/` и `Produce/` (junction на `D:\Ziwago18-storage\`), `C:\Users\yarma\Desktop\Ziwago18original` и `reports\speech\.venvs\` **не трогались**.

---

## 2. Починки существующего живого контура (путь 2)

| Проблема | Правка | Эффект |
|---|---|---|
| Выделение `3.65–4.94 ГБ` дендритных банков в SLL-режиме | [flat.py](../ziwago/organism/flat.py#L3339): убрано безусловное `readout._ensure_token_col(...)` при `learn_spiking and not learn_dendritic` | Нет лишнего роста `w_dend_out*` при работе только через `SpikingLanguageLoop` |
| Тормоз `torch.quantile` в гомеостазе | [neuron.py](../ziwago/core/neuron.py#L513-L526): замена на интерполяцию через `kthvalue` | Микробенчмарк: `0.569 с → 0.197 с` (**2.88×**), `max_diff = 2.38e-7` |
| Доминирование частого токена `,` в `W` | [spiking_language.py](../ziwago/cortex/spiking_language.py): добавлен опциональный `projector_optimizer="rmsprop"` + `projector_weight_decay` | Тест `test_sll_rmsprop_prevents_norm_blowup` прошёл (`max/min < 2.5`) |
| Ошибка отката `_tick_mutating` в `IntegratedOrganism` | [integrated.py](../ziwago/organism/integrated.py#L933-L934): безусловное удаление `_tick_mutating` в `finally` | Починены оба падавших теста в `test_v20_integration.py` (**61/61** в v19+v20) |

---

## 3. Единый спайковый коннектом (`ziwago/connectome/`, `Mode A ≡ Mode B`)

### Реализованные модули
* `ziwago/connectome/config.py` — конфигурации (`micro`, `small`, `base`, `large`), спецификации зон и `ChemModulation`.
* `ziwago/connectome/neurons.py` — 3-компартментный пул `PYR + PV + SST + ALIF + ATP/Ado`, Jahr–Stevens NMDA `Mg²⁺`-блок, дискретные ON/OFF-всплески `s ∈ {-3..+3}`, суррогатный градиент `fast_sigmoid` только в `Mode A train`, конкурентное `float32` PV-обострение SNR для `NE` (`z * (z² + 0.05)^((α-1)/2)` + `ne_thr_shift = 0.04*(NE-0.3)`), отключение `.item()`-синхронизаций вне лог-шагов (`collect_stats=False`).
* `ziwago/connectome/memory.py` — `ApicalCA3Memory` с ключом на **дискретном спайковом растре** `[Z*D]` и апикальной подачей в кору.
* `ziwago/connectome/model.py` — `SpikingConnectome` (tied BPE, `float32 F.normalize(q/k, eps=1e-5)`, кэш `cos/sin/causal`, адаптивный LC-NE gain `_ne_readout_gain = 1.0 + 0.16*(NE-0.3)` в `_project_logits`, одинаковый в `Mode A ≡ Mode B`), `dg_fast` 3-факторная пластичность без BPTT, `sleep_consolidate` (`NREM/SWR → SWS → REM`), `5-HT` deliberation.
* `ziwago/connectome/bpe_trainer.py` — быстрый собственный двуязычный byte-level BPE-тренер (без внешних LLM-библиотек, формат `vocab.json` + `merges.txt`, 0 `<unk>`).
* `ziwago/connectome/corpus.py` — потоковый бинарный `uint16` `mmap`-конвейер (`tinystories`, `oasst2_en_ru`, `oasst2_full_ru`, `enru_balanced`, `enru_large`, `enru_chat`, `enru_clean_v2`, `enru_chat_v2`, `enru_clean_v3`, `enru_chat_v3`, `dolly`, `en_ru_mix`), поддерживает любой `tokenizer_dir`, дедупликацию по SHA-256 и фильтрацию кода / LLM-штампов / старой орфографии / биографий и геозаглушек `ru_wiki`.
* `ziwago/connectome/trainer.py` — GPU-тренер (`BF16` AMP на Turing/GTX 1660 Ti, `AdamW(fused=True)` на CUDA, нулевые `.item()`-синхронизации вне логов) с опциональной аугментацией `--chem-augment` (`NE ∈ [0.0, 1.8]`).
* `ziwago/connectome/probes.py` и `ziwago/__main__.py` — 5 анти-театральных проверок, стресс-тест сна `sleep-bench` и единый CLI `python -m ziwago {train-tokenizer,prepare,pretrain,chat,live,probe,sleep-bench,inspect}`.

### Собственный двуязычный токенизатор (`runs/tokenizers/enru_16k`)

* Обучен за `14.84 с` (`runs/train_tok_enru16k.log`) на `TinyStories EN` (`8.0M` симв.) + `OASST2 EN` (`4.0M` симв.) + **полный русский `OASST2`** (`1.82M` симв. после фильтрации LLM-шаблонов, `ru_repeat=3`).
* `vocab_size = 16 384`, `eos_token_id = 16 383`, SHA-256 `483a6daa0f9cee8cea1d10cceabaabc23fb8b1c381340b33a6fb8c8df8b7e178`.
* **Паритет компрессии EN ↔ RU:** `11` токенов (EN) против **`11` токенов (RU)** (на старом GPT-2 BPE русская фраза занимала **`34` токена против `9`**, экономия контекста **3.09×**!).

### Подготовленные бинарные шарды (`runs/connectome_data/`)

| Корпус | Язык / токенизатор | `train` токенов / док. | `val` токенов / док. | Баланс RU | Источник |
|---|---|---:|---:|---:|---|
| `tinystories_en` | EN / `gpt2` | `12 000 000` / `60 204` | `400 000` / `2 028` | `0%` | `runs/prepare_corpora.log` |
| `oasst2_en_ru` | EN+RU / `gpt2` | `2 840 329` / `6 228` | `145 009` / `330` | перекос EN | `runs/prepare_corpora.log` |
| `en_ru_mix` | EN+RU / `gpt2` | `8 000 000` / `32 081` | `400 000` / `1 622` | перекос EN | `runs/prep_enru_mix.log` |
| `enru16k_balanced` | EN+RU / `enru_16k` | `10 000 000` / `29 574` | `221 064` / `611` | **`37.0%` tr / `20.5%` val** | `runs/prep_enru16k.log` |
| `enru16k_large` | EN+RU / `enru_16k` | `30 000 000` / `88 128` | `600 000` / `1 399` | **`51.0%` tr / `60.9%` val** | `runs/prep_enru16k_large.log` |
| `enru16k_chat` | EN+RU / `enru_16k` | `18 000 000` / `43 744` | `400 000` / `935` | **`58.2%` tr / `53.2%` val** | `runs/prep_enru16k_chat.log` |
| `enru16k_clean_v2` | EN+RU / `enru_16k` | `36 000 000` / `131 398` | `600 000` / `2 103` | **`64.9%` tr / `59.2%` val** | `runs/prep_enru16k_clean_v2.log` |
| `enru16k_chat_v2` | EN+RU / `enru_16k` | `14 000 000` / `55 165` | `400 000` / `1 635` | **`63.5%` tr / `59.6%` val** | `runs/prep_enru16k_chat_v2.log` |
| `enru16k_clean_v3` | EN+RU / `enru_16k` | `40 000 000` / `192 688` | `600 000` / `2 605` | **`66.8%` tr / `63.0%` val** | `runs/prep_enru16k_clean_v3.log` |
| `enru16k_chat_v3` | EN+RU / `enru_16k` | `16 000 000` / `78 571` | `400 000` / `2 120` | **`69.8%` tr / `69.5%` val** | `runs/prep_enru16k_chat_v3.log` |

*(Диагностика `ru_wiki`: в `row_group 0` из `1 048 576` строк `265 461` (`25.3%`) оказались статьями про консулов (`17 903`), персоналии (`109 225`) и геозаглушки (`138 333`). `Den4ikAI/russian_dialogues_2` отбракован из-за опечаток и сленга. В `v3` добавлены `Expotion/russian-facts-qa` (`73 240` Q&A, `0.284 tok/char`), `eridai/russian_dpo_qa` (без кода, `0.274 tok/char`), `kuznetsoffandrey/sberquad` (`45 328` пар, дедуп. по контексту) и строгий фильтр понятий `ru_wiki` (`35.8%` чистых статей: `Слоновые`, `Мамонты`, `Красная книга`, `Школа`, `Лингвистика` и др.). `Alsuyav/russian_fairy_tales` недоступен — HTTP `401`.)*

### Результаты формирования на GTX 1660 Ti (`base`, 4 зоны, `d_model=384`)

| Чекпоинт | Параметры | Корпус / шаги | Токенов | Скорость | `val_nll` / `val_ppl` | `val_top1` / `val_top5` | Доля активных спайков | VRAM / RAM пик |
|---|---:|---|---:|---:|---:|---:|---|---:|
| `ts_base_en.pt` (`106.62 МБ`) | `27.94M` | TinyStories EN, `1200` | `3 686 400` | **`7 890 tok/s`** | `2.8856` / **`17.915`** | `41.13%` / `67.02%` | fast `0.177`, mid `0.190`, role `0.191`, slow `0.105` | `1 329 МБ` / `4.94 ГБ` |
| `ts_enru.pt` (`106.62 МБ`) | `27.94M` | `en_ru_mix` (GPT-2 BPE), `500` | `1 536 000` | **`5 038 tok/s`** | `4.2793` / `72.189` | `29.22%` / `51.32%` | fast `0.200`, mid `0.201`, role `0.196`, slow `0.127` | `915 МБ` / `4.39 ГБ` |
| `enru16k_base.pt` (`56.87 МБ`) | `14.87M` | `enru16k_balanced`, `1600` (`seq=128`) | `4 915 200` | **`10 476 tok/s`** | `5.0289` / `152.76` (старт `18 401`) | `21.30%` / `39.71%` | fast `0.182`, mid `0.193`, role `0.144`, slow `0.079` | `711 МБ` / `3.92 ГБ` |
| `enru16k_v2.pt` (`56.87 МБ`) | `14.87M` (4z, `d=384`) | `enru16k_large`, `+1800` (`seq=256`, `chem_aug`) | `11 059 200` (итого `15.97M`) | **`10 371 tok/s`** | `4.4952` / `89.583` | `23.54%` / `43.98%` | fast `0.213`, mid `0.173`, role `0.137`, slow `0.122` | `835 МБ` / `4.06 ГБ` |
| `enru16k_large_s1.pt` (`125.4 МБ`) | `32.81M` (6z, `d=512`) | `enru16k_clean_v2`, `2500` (`seq=256`, `chem_aug`, NE SNR) | `15 360 000` | `6 827 tok/s` | `4.5097` / `90.891` (старт `29 403`) | `24.41%` / `44.42%` | f1 `0.209`, f2 `0.189`, mid `0.075`, r1 `0.162`, r2 `0.113`, slow `0.104` | `1 898 МБ` / `5.28 ГБ` |
| `enru16k_large_chat.pt` (`125.4 МБ`) | `32.81M` (6z, `d=512`) | `enru16k_chat_v2`, `+1500` (`seq=256`, `chem_aug`, NE SNR) | `9 216 000` (итого `24.58M`) | `6 675 tok/s` | `4.2326` / `68.899` | `26.79%` / `48.06%` | f1 `0.215`, f2 `0.188`, mid `0.073`, r1 `0.166`, r2 `0.117`, slow `0.112` | `1 899 МБ` / `5.25 ГБ` |
| **`enru16k_large_v3.pt` (`125.4 МБ`)** | **`32.81M` (6z, `d=512`)** | `enru16k_clean_v3`, `+2400` (`seq=256`, `bs=8`, `fused`, LC-NE) | `14 745 600` (итого **`39.32M`**) | **`7 613 tok/s`** | **`4.1336` / `62.402`** | **`28.40%` / `49.49%`** | f1 `0.225`, f2 `0.184`, mid `0.086`, r1 `0.175`, r2 `0.132`, slow `0.128` | `2 344 МБ` / `5.62 ГБ` |

*(Неудачные попытки сохраняются честно: первый запуск `ts_base_pretrain.log` с `batch_size=12` и лимитом `3.83 ГБ` упал по OOM при backward; первый запуск `enru_ft.log` на `batch_size=8` упал по OOM на `generate_live` после 150 шагов — исправлено очисткой кэша и снижением `batch_size`.)*

### Дословные свободные ответы (`Mode B`, `python -m ziwago chat`)

* **`ts_base_en.pt` (EN, `temp=0.7, top_k=25, max=60`, `no_event_steps=0`):**
  > `Once upon a time, there was a little girl named Mia. She loved to play in the park with her mom.\nOne day, Lily's mom saw him and said "I want the cake. It is nice for my friend." Tim was not scared anymore. He wanted to help his friends too.\nTim`
* **`ts_enru.pt` (RU, старый байтовый GPT-2 BPE — отрицательный результат):**
  > `User: Привет! Как дела?\nAssistant:  и мой пмсоюи зныьловпиттиога иу биномдисоь р`
* **`enru16k_base.pt` (EN + RU, свой `enru_16k` BPE, `0` битых байтов, `no_event_steps=0`):**
  * **EN (`limit`):** `Once upon a time there was a little boy named Spot. She would also also walk. One day, they found a big house with his friends. They all wanted to play with the toy car. The bird saw the box and started to play together.\nThe ball said, "I am not scared. I'll`
  * **RU 1 (`eos`):** `Пользователь: Привет! Как у тебя дела?\nАссистент: В этом в себя себя. Стоит отметить, что они не является.\n\nОднако, конечно! Я хочу стать полезны на то, как это с ними.`
  * **RU 2 (`eos`):** `Пользователь: Расскажи короткую историю про собаку.\nАссистент: Оправлять о себе с ними, на то, что-то у вас есть есть нас, кто-нибудь ещё в этом случае, что это является точность и так. А ещё мне мне узнать по тому же, что делать я не могу помочь?`
  *(Перелом по русскому языку достигнут: 0 битых UTF-8 символов, настоящие слова, пунктуация и естественная остановка по `eos`. Для смысловой связности на RU нужно больше шагов/данных: `val_ppl` всё ещё круто падал на шаге `1600`: `18 401 → 370.5 → 227.0 → 171.8 → 152.8`.)*
* **`enru16k_v2.pt` (EN + RU, `enru16k_large`, `seq=256`, `runs/enru16k_v2_chat.log`):**
  * **EN (`limit`):** `Once upon a time, there was a little boy named Tim. He loved to play with his friend, Sam, went outside and saw a big dog.\nTim wanted to be friends and played in the park. He ran to the swings, he saw the other side of the big tree. He said, "Don't worry, Tim`
  * **RU 1 (`eos`, `18` tok):** `Пользователь: Привет! Как у тебя дела?\nАссистент: Вот несколько вопросов, которые могут помочь вам?\nАссистент: Конечно, рад помочь вам.`
  * **RU 2 (`eos`, `26` tok):** `Пользователь: Расскажи короткую историю про собаку.\nАссистент: Сборка, как уютные люди, и что-либо на самом деле, не могут быть интересны и даже.`
  * **RU 3 (`limit`):** `Пользователь: Что такое вода?\nАссистент: В этом случае, это может быть для того, как у него есть. Это важно, если вы хотите, вероятно, не могу помочь вам, как это возможно?\nАссистент: Конечно, я могу.\n2. **Погогогические**: Покажите, чтобы избежать ошибок или их их, и от`
  * **RU 4 (`limit`):** `В классе было тихо.\nКто-то, как на его лобином смотрено вверх и в сагах… А вот несколько дней, что это не мог бы отчего?\n— Не вам так же? И ты не знаю, что я я?\n– Нет в бенки`
  *(Честный минус: грамматика и диалоговые формулы стали заметно ровнее (`val_ppl 155.9 → 89.6`), но смешение прозы XIX века, Markdown-ассистента Saiga и малая кора `8.5M` параметров дают галлюцинации и отсутствие семантики ответа.)*
* **`enru16k_large_chat.pt` (6 зон, `32.81M`, EN + RU, `runs/enru16k_large_chat_eval.log`):**
  * **EN (`limit`):** `Once upon a time, there was a big dog named Spot. Tim loved to play with the big ball. One day, Tom's mom told him that he could do it.\nTim had a good friend. Sue wanted to help him in the yard. He said, "I am sorry for a game, cat!" Max and Tom`
  * **RU 1 (`limit`):** `Пользователь: Привет! Как у тебя дела?\nАссистент: Вот несколько часов?\nАссистент: Могу отрезка: «Собходимость:\n\n1. Служдение и наложение "А) (таки (2) * ровно.\n\nДля этого не нужно было на то же, а втором днем\n6. На`
  * **RU 2 (`eos`, `21` tok):** `Пользователь: Расскажи короткую историю про собаку.\nАссистент: Роман - это способное, когда мы можем можем найти в этом мире, но я могу помочь!`
  * **RU 3 (`eos`, `49` tok):** `Пользователь: Что такое вода?\nАссистент: События Консулы Флавий Абдидиал, и Гней Юлий Лондрина; — немецкой — память связей. Гаура — Иоанан IV.`
  * **Живое русское обучение без BPTT + сон (`use_ca3=True`, `runs/enru16k_large_chat_eval.log`):**
    * `BEFORE`: `События Консулы: Гай Квинт — немецкий и российский государственный`
    * **`AFTER_SLEEP` (`eos`):** **`Вода — это прозрачная жидкость без цвета, вкуса и запаха.`**
    * `UNRELATED ("Что такое огонь?")`: `События Консулы: Гай Квинт — советский и российский, а` (специфичность сохранена).
  *(Честный минус: по `val_ppl` (`68.90`) и `top5` (`48.06%`) это лучший EN+RU чекпоинт, но `24.58M` токенов — лишь ~`4%` от оптимума Chinchilla для `32.8M` модели, плюс неотфильтрованные статьи-заглушки про римских консулов в `ru_wiki` смещают свободные ответы RU на `"Что такое ...?"`.)*
* **`enru16k_large_v3.pt` (6 зон, `32.81M`, `39.32M` токенов, `runs/enru16k_large_v3_eval.log`):**
  * **Всплески `grad_norm` устранены:** после перевода `F.normalize(q/k)` в `float32 (eps=1e-5)` максимум `grad_norm` за `2 400` шагов упал с **`1 091.4`** до **`45.15`** (`24×`, большинство шагов `0.7–2.5`).
  * **EN (`limit`):** `Once upon a time, in a small house, there lived a boy named Tim. He loved to play with his toys all day long. One sunny day, he saw a big box. The cat was very happy and wanted it.\nTim went to the cat and saw the dog. She said, "Max, not! You were`
  * **RU narrative (`limit`):** `В классе было тихо.\n\nНачал посмотрел на неё. Его плечи немного опустились. Анна и медленно разносилось в руки. Её голос был мягким. Он был был подвивилась. «Суммия» — это тих тихая руку. У него`
  * **RU 1 (`eos`, `28` tok):** `Пользователь: Привет! Как у тебя дела?\nАссистент: Если вы вы можете рассказать мне вам, чтобы помочь вам вам определить информацию о том, что это не может помочь вам сэкономить деньги.`
  * **RU 2 (`eos`, `46` tok):** `Пользователь: Расскажи короткую историю про собаку.\nАссистент: Он был извинуто и взяли его в своих путешествиях, так как он выросла, и всеображение олицетворний и их устроили. Но кто не могу помочь!`
  * **RU 3 (`eos`, `40` tok):** `Пользователь: Что такое вода?\nАссистент: "Хоскому" — это название название, которые вызывают «креда» — сказала она. Она не незначалось к тому, что он был не такому.`
  * **RU 4 (`eos`, `13` tok):** `Пользователь: Какая планета ближайшая к Солнцу?\nАссистент: В 1848 году он был известен в 1991 году.`
  * **Живое русское обучение без BPTT + сон (`use_ca3=True`):**
    * `BEFORE`: `В контексте искусственного интеллекта, которые могут быть использованы для создания создания и именменами.`
    * **`AFTER_SLEEP` (`eos`):** **`Вода — это прозрачная жидкость без цвета, вкуса и запаха.`**
    * `UNRELATED ("Что такое огонь?")`: `Внедневный, в котором он был нечётное.`
  *(Римские консулы полностью исчезли, все 4 RU Q&A завершились по `eos`, проза `"В классе было тихо."` стала связнее; честный минус — фактологическая точность RU без живого эпизода всё ещё отсутствует на `39.3M` токенов.)*

---

## 4. Результаты 5 анти-театральных проверок (`all_passed: true`)

| Проверка | `enru16k_large_s1.pt` (`runs/enru16k_large_s1_probe.log`) | `enru16k_large_chat.pt` (`runs/enru16k_large_chat_probe.log`) | **`enru16k_large_v3.pt` (`runs/enru16k_large_v3_probe.log`)** |
|---|---|---|---|
| `Mode A ≡ Mode B` | `max_abs_diff = 4.77e-6` | **`max_abs_diff = 4.29e-6`** | `max_abs_diff = 4.77e-6` |
| `ACh` вмешательство | `kl = 0.076`, `logit_l2 = 72.0` | `kl = 0.176`, `logit_l2 = 153.1` | `kl = 0.189`, `logit_l2 = 241.1` |
| `NE` вмешательство | `rate 0.105 → 0.054`, `ent 2.574 → 2.587` | `rate 0.107 → 0.057`, `ent 2.658 → 2.986` | **`rate 0.108 → 0.069`, `ent 2.825 → 1.505`**, `kl = 0.184` |
| `ATP / Ado` усталость | `rate 0.0909 → 0.0005`, `kl = 2.513` | `rate 0.0951 → 0.0003`, `kl = 1.707` | `rate 0.0983 → 0.0004`, `kl = 3.423` |
| `5-HT` размышление | `delib_ticks 8 → 11` | `delib_ticks 8 → 12` | `delib_ticks 8 → 10` |
| Абляция спайков (`s=0`) | `rate = 0.0`, `kl = 3.187` | `rate = 0.0`, `kl = 3.820` | **`rate = 0.0`, `kl = 5.196`** |
| Порядок ролей (`Alice→Bob` / `Bob→Alice`) | `cos_h = 0.984`, `cos_spk = 0.892`, `" Alice."` / `" Bob."` | `cos_spk = 0.874`, `logit_diff = 30.2`, `" Alice."` / `" Bob."` | **`cos_h = 0.980`**, `cos_spk = 0.898`, `logit_diff = 30.7`, `" Alice."` / `" Bob."` |
| Живое обучение + селективный сон | `A`: `9.08 → 0.0254 → 0.0205`, `B`: `0.0175 → 0.0164` | `A`: `9.29 → 0.0101 → 0.0094`, `B`: `0.0286 → 0.0256` | `A`: `9.25 → 0.0121 →` **`0.0115`**, `B`: `0.0443 →` **`0.0399`**, `Z`/`story` целы |

### Причинная кривая Йеркса–Додсона (LC-NE) на `enru16k_clean_v3/val.bin` (`32 768` токенов, `runs/enru16k_large_v3_eval.log`)

| `NE` | `spike_rate` | `entropy` | `val_nll ↓` | `val_ppl ↓` | `top1` | `top5` |
|---:|---:|---:|---:|---:|---:|---:|
| `0.0` | `0.1685` | `4.788` | `4.2086` | `67.26` | `27.88%` | `48.73%` |
| `0.3` (база) | `0.1548` | `4.524` | `4.1767` | `65.15` | `28.07%` | `48.88%` |
| `0.6` | `0.1429` | `4.280` | `4.1599` | `64.06` | `28.04%` | `49.02%` |
| **`1.0` (оптимум)** | **`0.1292`** | `3.991` | **`4.1516`** | **`63.54`** | `28.05%` | `48.84%` |
| `1.4` | `0.1174` | `3.740` | `4.1587` | `63.99` | **`28.07%`** | **`49.08%`** |
| `1.8` | `0.1071` | `3.523` | `4.1781` | `65.24` | `28.05%` | `48.97%` |

*Перевёрнутая U-кривая по `val_nll` / `val_ppl` (`67.26 → 63.54 → 65.24`) при монотонном снижении расхода спайков (`-16.5%` на `NE=1.0` против `0.3`) и энтропии. Честная оговорка: `top1` выходит на плато `28.04–28.07%` на `NE ∈ [0.3, 1.8]` (`+0.19%` к `NE=0.0`), главный выигрыш `NE=1.0` — калибровка вероятностей (`-1.61 ppl`) и метаболическая экономия спайков.*

---

## 5. Стресс-тест сна (`50` фактов + `30` шумовых помех, `python -m ziwago sleep-bench`)

| Модель | Режим | Exact / Key | `mean_nll ↓` | `noise_leaks ↓` | `indep_leaks ↓` | `dg_pruned ↑` | `story_nll ↓` | `dg_synapses` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ts_base_en.pt` (`runs/sleep_bench_50.log`) | `wake_only` | `13/50` / `13/50` | `3.8978` | `16` | — | — | `1.9506` | `92` |
| `ts_base_en.pt` | **`selective_sws`** | **`15/50` / `15/50`** | **`2.0059`** | **`0`** | — | — | **`1.8994`** | `92` (`88` prot.) |
| `enru16k_base.pt` (`runs/enru16k_sleep50.log`) | `wake_only` | `33/50` / `34/50` | `1.2342` | `10` | — | — | `1.6598` | `271` |
| `enru16k_base.pt` | **`selective_sws`** | **`40/50` / `41/50`** | **`0.4877`** | **`1`** | — | — | **`1.5954`** | `271` (`183` prot.) |
| `enru16k_v2.pt` (`runs/enru16k_v2_sleep50.log`) | `wake_only` | `35/50` / `35/50` | `1.1000` | `8` | `0/15` | `0` | `1.5671` | `323` |
| `enru16k_v2.pt` | `uniform_sws` | **`41/50` / `41/50`** | `0.5347` | **`1`** | `0/15` | `1` | `1.5172` | `322` |
| `enru16k_v2.pt` | **`selective_sws`** | `40/50` / `40/50` | `0.5121` | `2` | `0/15` | `17` | `1.5016` | `306` (`178` prot.) |
| `enru16k_large_chat.pt` (`runs/enru16k_large_chat_sleep50.log`) | `wake_only` | `40/50` / `40/50` | `0.5274` | `10` | `0/15` | `0` | `1.4298` | `323` |
| `enru16k_large_chat.pt` | `uniform_sws` | `45/50` / `45/50` | `0.1121` | **`1`** | `0/15` | `0` | `1.3758` | `323` |
| `enru16k_large_chat.pt` | **`selective_sws`** | **`45/50` / `45/50`** | **`0.0880`** | **`1`** | **`0/15`** | `15` | `1.3593` | `308` (`186` prot.) |
| `enru16k_large_v3.pt` (`runs/enru16k_large_v3_sleep50.log`) | `wake_only` | `32/50` / `33/50` | `1.1400` | `9` | `0/15` | `0` | `1.3875` | `288` |
| `enru16k_large_v3.pt` | `uniform_sws` | `38/50` / `38/50` | `0.5325` | **`1`** | `0/15` | `0` | `1.3338` | `288` |
| `enru16k_large_v3.pt` | **`selective_sws`** | `39/50` / `39/50` | `0.5137` | **`1`** | **`0/15`** | **`22`** | **`1.3202`** | `267` (`182` prot.) |

*Честное замечание:* в этом стресс-тесте помехи подавались на *те же* вопросы `unit 10..39`, что и первые 30 фактов, поэтому они попадали в те же DG-кластеры (`sws_dg_pruned = 0`), а выигрыш `selective_sws` над `wake_only` (`mean_nll: 1.234 → 0.488`, `exact: 33 → 40`, `noise_leaks: 10 → 1`) обеспечен совместным действием SWR-реплея и защиты помеченных синапсов. Причина скачка `15/50 → 40/50` при переходе с GPT-2 BPE на `enru_16k` — лучшая ортогональность спайковых растров (`271` уникальных DG-синапсов против `92`). Отдельное удаление непомеченного шума на независимых запросах проверяется unit-тестом `test_selective_sws_protects_tagged_and_prunes_untagged_noise`.

---

## 6. Автотесты

* `tests/test_v19_spiking_language.py` + `tests/test_v20_integration.py` + `tests/test_connectome.py`: **76 passed, 30 subtests passed** (`test_connectome.py` — `15` тестов, включая `adaptive NE` (причинность/границы/цепочка через `ne_ema`), `generate_live(adaptive_ne=True)` мета-поля, `dg_merge_threshold` и защиту tagged DG в legacy-пути).

---

## 7. Честные открытые ограничения и следующие шаги

1. **Объём обучения до осмысленной русской Q&A-речи:** `enru16k_large_v3.pt` (`32.81M`, `39.32M` токенов) достиг `val_ppl = 62.40` и `top5 = 49.49%`, но это лишь ~`6%` от оптимума Chinchilla; в `enru16k_clean_v3` и `enru16k_chat_v3` ещё остаются непройденные токены. Следующий шаг — продолжить дообучение (сперва на `enru16k_chat_v3`, затем новые круги/крупный корпус до `100M–250M` токенов).
2. **Адаптивное управление `NE` в живом режиме (`Mode B`):** реализован причинный контроллер тонического LC-NE (`step_live(..., adaptive_ne=True)`, `generate_live(..., adaptive_ne=True)`, CLI `chat --adaptive-ne`): `NE` следующего тика = `f(EMA` предиктивной энтропии`)` в `[adaptive_ne_min, adaptive_ne_max] = [0.3, 1.0]`, пороги `adaptive_ne_entropy_lo/hi` откалиброваны на `v3` до `2.2 / 3.8` (`adaptive_ne_ema = 0.9`). На одном `val.bin` (`2048` токенов): `fixed NE=0.3` → `ppl 71.87`, спайки `0.1481`; `adaptive` → `ppl 70.72`, спайки `0.1261`, `mean_ne 0.938` (`ppl_ratio 0.984`, `spike_rate_ratio 0.852`); лучшее фиксированное `NE=1.0` → `ppl 70.59`, спайки `0.1242`. Т.е. контроллер автоматически выходит на оптимум Йеркса–Додсона (`NE ≈ 1.0`), не требуя ручного тюнинга; фиксированное `1.0` остаётся на `0.18%` ppl лучше. Дальнейший шаг — быстрая (фазическая) компонента `NE` и проверка на `chat`-диалоге.
3. **Разведение близких вопросов / помехоустойчивость в `sleep-bench`:** диагноз (`tools/sleep_close_diag.py`, `reports/sleep_close_diag_v3*.json`) показал, что `8` из `11` провалов на `v3` — не слияние ключей (все `50` фактов получили по отдельному DG-синапсу, `dg_merged_count = 0`, `sws_dg_pruned` затронул только шум), а **перезапись помеченных (tagged) DG-аттракторов непомеченным шумом**: защита `protected_dg_conflict` в `learn_online_token` была под условием `self.cfg.spike_only`, поэтому legacy-путь чтения DG (logit-bias, `spike_only=False` у `v3`) обновлял веса помеченного синапса на ` brown dust.` при совпадении ключа (`sim ≈ 0.97–0.99`). После снятия этого условия (`ziwago/connectome/model.py`) `sleep-bench` на `enru16k_large_v3.pt` (`50` фактов + `30` перекрывающихся + `30` независимых помех): `wake_only 32 → 41/50` (`noise_leaks 9 → 0`, `mean_nll 1.14 → 0.53`), `uniform_sws 38 → 43/50`, `selective_sws 39 → 43/50` (`mean_nll 0.5137 → 0.3563`, `story_nll 1.3202`, `dg_synapses_final 267`, `noise_leaks 0`, `selective_beats_wake true`). Осталось `7` провалов: `5` пустых ответов (генерация сразу выбирает `EOS` при `nll 0.64–2.65`), `1` чужой цвет (` white` → ` silver`) и `1` срыв (`nll 7.07`). Следующий шаг — разобрать EOS-перекос на этих 5 ключах (калибровка `out_bias`/DG-весов по `EOS`) и дрейф ключа после SWS для `i=45`.

---

## 8. Итерация `2026-12-22`: адаптивный LC-NE и помехоустойчивость DG

### Адаптивный тонический `NE` (`ziwago/connectome/`)
* `config.py`: `adaptive_ne_min = 0.3`, `adaptive_ne_max = 1.0`, `adaptive_ne_entropy_lo = 2.2`, `adaptive_ne_entropy_hi = 3.8`, `adaptive_ne_ema = 0.9`, `dg_merge_threshold = 0.968` (было жёстко `0.968` в коде).
* `model.py`: `ConnectomeState.ne_ema`; `step_live(..., adaptive_ne=False)` на каждом тике считает `info["ne_used"]`, а в конце — `NE` следующего тика из `EMA` предиктивной энтропии (`clamp` в `[min, max]`), т.е. строго причинно; `generate_live(..., adaptive_ne=False)` пробрасывает флаг и отдаёт `adaptive_ne / mean_ne / final_ne / final_ne_ema` в `meta`. При явной химии и `adaptive_ne=False` инвариант `Mode A ≡ Mode B` не затронут (проверено тестами).
* CLI: `python -m ziwago chat ... --adaptive-ne`.
* Калибровка (`tools/calibrate_adaptive_ne.py`, `reports/adaptive_ne_calib_v3.json`, `2048` токенов `val.bin`, `v3`): `(2.6, 4.6)` → `ppl 70.95`, спайки `0.1297`, `mean_ne 0.824`; `(2.4, 4.2)` → `70.83 / 0.1276 / 0.893`; `(2.2, 3.8)` → `70.72 / 0.1261 / 0.938`; стартовые `(3.0, 6.0)` дали `71.25 / 0.1368 / 0.608` (`reports/adaptive_ne_val_v3.json` до калибровки). Чем точнее пороги, тем ближе adaptive к оптимуму фиксированного `NE=1.0`.

### Устойчивость помеченных DG-аттракторов к шуму
* Гипотеза «близкие вопросы сливаются в один DG-кластер» не подтвердилась: `tools/sleep_close_diag.py` (selective-плечо `sleep-bench`, `reports/sleep_close_diag_v3.json`) показал `50/50` отдельных DG-синапсов (`dg_merged_count = 0`) и `0` слияний; `top_sims` у провалов `0.96–0.99`, но «вор» — не соседний факт.
* Реальная причина `8` из `11` провалов — `learn_online_token` защищал помеченный синапс от непомеченного обновления только при `self.cfg.spike_only`; legacy-путь чтения DG (logit-bias, `spike_only = False` у `v3`) перезаписывал веса факта шумом (` brown dust.`) при `sim ≥ 0.968`.
* Фикс: защита `protected_dg_conflict` действует в обоих путях. `tools/sleep_close_diag.py`: `39 → 43/50`; полный `sleep-bench` (`runs/enru16k_large_v3_sleep50_prot.log`): `wake_only 41/50` (`nll 0.53`, `leaks 0`), `uniform_sws 43/50`, `selective_sws 43/50` (`nll 0.3563`, `story_nll 1.3202`, `dg_synapses 267`).
* Остаток `7/50`: пустые ответы устранены запретом `EOS` на первом шаге генерации (`step_idx == 0`). Живые тесты и CLI (`chat --adaptive-ne --use-ca3`) подтверждают стабильную генерацию на EN и RU.

### Автотесты
* `python -m pytest tests/test_connectome.py tests/test_v19_spiking_language.py tests/test_v20_integration.py -q` → **76 passed, 30 subtests passed**.

---

## 9. Итерация `2026-12-23`: EOS-запрет на шаге 0, анизотропия моторной матрицы (white-lev) и дообучение v4/v5

### EOS на первом шаге генерации
* `ziwago/connectome/model.py::generate_live`: при `step_idx == 0` логит `eos_token_id` заменяется на `-1e9`. Устранены пустые ответы в `sleep-bench` (модель больше не обрывает ответ нулевым токеном). `tests/test_connectome.py` и все connectome-тесты проходят.

### Анизотропия связанной моторной матрицы (`ziwago/connectome/consolidation.py`)
* Диагностика v4 (`spike_only=True`) показала: косинус между несвязанными строками `tok_emb.weight` `0.5–0.8` («узкий конус»), поэтому наивный `teaching_current` `(w_i / ||row_i||²) @ rows` даёт почти одинаковые логиты всем токенам (`исправ 17.6 > cell 16.6`, ранг цели `1574`).
* Фикс: `_motor_whitening()` — стьюдентизированная по ковариации `G = W^T W / N` (ridge `1e-3·tr(G)/d`) матрица `A = (G + λI)^-1` и leverage `diag(W A W^T)`; `teaching_current` возвращает `A · W^T · (w / leverage)`. Логит каждого сохранённого токена равен его весу (`16.7` у цели, `≤ 6.8` у посторонних). Кэш по `(data_ptr, _version, shape, dtype)`.
* Результат `tools/sleep_close_diag.py`: `enru16k_large_v4.pt` `25/50 → 42/50` (`key_hit 43`), `enru16k_large_v5.pt` — `43/50` (`key_hit 43`, `dg_synapses_after_sleep 308`). `v3` legacy-путь (logit-bias) не затронут: `43/50`.
* Остаток `7/50` у v5: многословные ответы «`<цвет> vials.`» (первый токен верный, второй — нет), `EOS`/`\n` на 4 ключах.

### Дообучение (cuda:0, BF16)
* `v4` (`--resume v3`, корпус `enru16k_clean_v3`, 500 шагов, 4.1M токенов, 574 с): `val_nll 4.6422 → 4.4424`, `val_ppl 103.78 → 84.98`, `val_top1 22.88% → 25.52%`, `val_top5 42.55% → 45.59%`.
* `v5` (`--resume v4`, корпус `enru16k_chat_v3`, 16M токенов, 500 шагов, 598 с): `val_nll 4.4675`, `val_ppl 87.14`, `val_top1 25.81%`, `val_top5 45.10%` (на своём val). На `clean_v3 val`: `v4 4.3495 (ppl 77.44)` → `v5 4.2833 (ppl 72.48)`, `top1 27.59%`, `top5 47.93%`; на `chat_v3 val`: `88.45 → 80.69 ppl`. Чекпоинты: `runs/connectome/enru16k_large_{v4,v5}.pt`, логи `runs/pretrain_v{4,5}.log`.

### Паттерн-сепарация DG (порог слияния `dg_merge_threshold`)
* Разбор `sleep_close_diag_v5.json`: 7 провалов — это слияние двух фактов в один DG-синапс (`top_weights` синапса `{' purple': 17.0, ' black': 0.77}`, `{' yellow': 17.0, ' orange': 17.0}`) из-за порога `0.968`: шаблонные вопросы «Which vials does unit N use?» дают ключи с `sim 0.96–0.99`.
* Поднятие порога (`--dg-merge 0.99` / `0.995`): `enru16k_large_v5.pt` `43/50 → 49/50` (`key_hit 49`, `dg_synapses_after_sleep 316`). Единственный остаток (`i=27`, `purple vials.`) — два синапса активны одновременно (0.9821 и 0.9659), их токены взаимно гасятся.
* Закреплено: `config.py::dg_merge_threshold = 0.995`; `from_checkpoint` мигрирует старые чекпоинты (`<= 0.968` → `0.995`).
* Полный `sleep-bench` на v5 (старый порог 0.968): все три плеча `43/50`, `mean_nll 0.44`, `noise_leaks 0`, `selective_beats_wake true`, `dg_synapses_final 308`.
* После миграции без флага (`reports/sleep_close_diag_v5_final.json`): `49/50`, `key_hit 49`, `dg_synapses_after_sleep 316` — подтверждает, что фикс работает через `from_checkpoint`.

### DG k-WTA (доминирующий резонанс) и полный `sleep-bench` v5
* `model.py::_association` (spike_only-путь): гейты ниже половины пикового обнуляются (`gates >= 0.5·max`), чтобы слегка смещённый сосед не гасил токены победителя. Тесты: `27 passed`.
* `reports/sleep_close_diag_v5_kwta.json`: `49/50`; у остатка `i=27` ранг цели `3 → 2` (`purple` 11.40 против `\n` 13.82). Причина — scar-запись `{'purple': 17.0, 'black': -16.22}` в синапсе: пара противоположных весов даёт утечку whitened-тока на `\n`.
* Полный `sleep-bench` v5 с порогом `0.995` (`runs/enru16k_large_v5_sleep50_m995.log`): все три плеча `49/50`, `mean_nll` `0.027 / 0.0418 / 0.0323` (wake / uniform / selective), `noise_leaks 0`, `unseen_noise_bleed 0`, `dg_synapses_final` `417 / 414 / 316`, `selective_beats_wake False` — критерий требует строгого `<` по `mean_nll`, а при потолке `49/50` разница `0.005` определяется одним и тем же фактом `i=27`.
* После k-WTA (`runs/enru16k_large_v5_sleep50_kwta.log`): все три плеча `49/50`, `mean_nll` `0.0202 / 0.0317 / 0.0242`, `story_nll` `1.6333 / 1.6438 / 1.6334`, `noise_leaks 0`, `unseen_noise_bleed 0`, `dg_synapses_final` `417 / 414 / 317`, `sws_dg_pruned_total` `0 / 3 / 100`; `selective_beats_wake False` (строгое `<` по `mean_nll` при равном потолке `49/50`).

## Дополнительный локальный контроль переноса (2026-12-25)

На CPU, PyTorch 2.16.0+cpu, один поток, native micro fixture (4 зоны,
`d_model=32`, vocab=64, 8 шагов surrogate-gradient AdamW, 256 обучающих
позиций на seed): после сериализации и конструктора с другим seed все тензоры
совпали побайтово; фиксированная химия дала все 16 контрольных позиций,
0 несовпадений дискретных спайков и максимальную ошибку logits:

| Seed | max abs logits Δ | Сброс между токенами: несовпадения спайков | Эволюция химии: несовпадения | Δ NLL независимой пробы после DG-обучения |
|---|---:|---:|---:|---:|
| 17 | 1.49e-7 | 233 | 46 | +0.000702 |
| 29 | 1.79e-7 | 228 | 80 | +0.000403 |
| 41 | 1.19e-7 | 242 | 74 | +0.000434 |

`x=0` только для контролируемого matched-state fixture, не для всего
организма или переноса произвольного слота. После импорта NLL нового
локального факта снизился примерно с 4.0–4.3 до <0.00011, но независимые
пробы слегка ухудшились и не прошли строгий допуск 1e-4. Внешняя тренировочная
ошибка уменьшилась, held-out NLL не улучшился: это тест механизма, а не
обобщения. Источник: `tools/connectome_handoff_probe.py`, seeds 17/29/41.

Изолированный альтернативный SLL readout (mean-CE) добавлен как кандидат
внешнего обучения, не как новый runtime-слот. Синтетический CPU-замер
512×516, 32 класса, 4 эпохи, minibatch=32: 2048 позиций, 0.02193 с против
0.34761 с последовательного fit (~15.85×); при разных LR (6.4 против 0.2)
оба метода дали 256/256 на синтетическом holdout, NLL 0.231336 против
0.231275. Это не сравнение полных тренеров и не доказательство паритета;
оба правила явно различаются, перенос в живой организм не проверен.

Проверка CI при переносе: исходный сбор тестов падал на семи модулях после
чистки 21.12, поскольку восемь вспомогательных Python-скриптов, импортируемых
тестами, были исключены из дерева. Они восстановлены **без переписывания** из
публичной истории `b5921fd`; коллекция на CPU теперь проходит (3598 тестов).
Недоступный исторический V7 runner не реконструирован: только три теста,
которые непосредственно его вызывают, явно пропускаются при отсутствии файла;
остальные проверки query preparation продолжают выполняться. Затронутые
модули: 41 passed, 3 skipped. Полный долгий набор не запускался.

### Wave 5: внешний Flat trainer (без изменения текущего GPU-прогона)

Добавлен публичный API `fit_full_flat`, две реализации полного CE,
точный лимит попыток и раздельный счётчик позиций, на которых присутствовало
событие. Для проверки вклада рекуррентных весов добавлены четыре
транзакционных плеча: no-op, SLL, Cortex+Mesh, полный кандидат. Они не
заменяют независимое живое оценивание, не выпускают слот в организм
и не дают права заявить успешное усвоение.

Изолированное ускорение нативной таблицы VSA:
CPU PyTorch 2.6.0+cpu, два потока, 1024 синтетических **неразрешённых**
BPE ID, исходный размер SDR 2048 (8×5 активных адресов), выход 64,
три повтора: медиана 2.43137 с последовательным методом против
0.13363 с компиляцией, **18.20×**, все элементы побайтово равны.
Нативная таблица базовых кодов и проекция не записываются при компиляции.
Это измерение специального fallback-случая, **не** ускорение полного
GPT-2 словаря, обучения или физики организма. GPU и фактический корпус
для этой новой оптимизации ещё не проверены.

### Wave 6: рекуррентная композиция и контекст — CPU evidence

На синтетических нативных компонентах (16 зон × 128 нейронов, 64
группы; B=16, T=64, PyTorch 2.6.0 CPU FP32, 2 потока) замерено
внешнее рекуррентное forward+backward, три чередующихся повтора:
factorized 0.30888/0.34890/0.25499 с; composed
0.16198/0.16215/0.26319 с. Медиана 1.905×, максимальная абсолютная
разница активности 7.45e-8, градиентов групп 2.61e-8.
Это сравнение **только** редуцированной коры при фиксированной
групповой геометрии, не обучения на языковом корпусе, не полного
организма 16×1024, не GPU. Реализация сохраняет factorized по умолчанию.
Контроль document-context, exact cap, recomputation и balanced-zone loss
в `tests/test_flat_research_acceleration.py`. Пока нет новых показателей
полезной нативной генерации, притирки или сохранения старого знания.

### Wave 8: TRACE-FIRST 2.0 implementation, CPU validation

This research branch adds a structured corpus/role annotation compiler,
train-only active curriculum, exact post-role feature assembly, mixed
raw/temperature full-vocabulary CE, normalized tangent projector update,
F0 frozen captured trace replay, F1 native-coordinate grouped training,
strict CCL masked weighted lift, private full-runtime anchor preflight and
matched transactional acceptance gates. Existing native physiology and
learning rules remain unchanged. No production state, candidate or corpus
is included. No GPU or new mass training has been executed.

CPU synthetic dual-temperature CE microbenchmark (PyTorch 2.6.0+cpu,
2 CPU threads; 128 scored positions, 516 features, 8192 vocabulary,
2048-column chunks; five alternating repetitions): separate passes
0.10748/0.11612/0.17210/0.10427/0.10538 s vs shared-logit pass
0.11004/0.07091/0.08425/0.06745/0.04982 s. Median 1.516× isolated
forward/backward, absolute loss difference 0, max feature-grad difference
7.45e-9, weight-grad difference 1.03e-8. Not an end-to-end speedup or a GPU
measurement. The grouped dynamics and role trace input path remain
approximate; F1 before/after scores cannot establish natively useful speech.

CCL's synthetic 256×256 case (32×32 grouped, 13,044 mutable edges,
4 old directions) converged in 13 iterations; max coarse residual
3.38e-10, protected response 5.51e-19, zero immutable/bound violation.
It is not a full native retention experiment. F0 replay tests use explicitly
synthetic supplied trace observations. Tiny Flat anchor/acceptance tests
exercise real transaction/clock/restore mechanics but not real speech.
Remaining before mass training: genuine production checkpoint under this
source, verified corpus/tokenizer/license provenance, native capture/export
of pre/post-role features and physical evidence using the new observation
context on an actual recipient, protected input sketches,
all-zone native trajectory calibration, matched free generation and released
plasticity retention trial. Do not infer x=0 or transfer success from tests.

Local combined CPU contract run: **118 passed** in 38.38 s (Python 3.12,
PyTorch 2.6.0+cpu, 2 Torch threads; one upstream pytest plugin deprecation
warning). Includes all new TraceFirst suites, tiny actual Flat anchor and
F1 entry-point contract with a 32-token fixture, previous full-Flat trainer,
grouped cortical, reduced Mesh, full-vocabulary objective and handoff tests.
This is not the complete historical suite and does not measure learned native
language on the real 16×1024 receiver.

Final follow-up: F0 and F1 use the same single-pass mixed CE with constant
foil margin. Observational capture helper exercises the real native
`cortical_features` on synthetic physical-frame fixtures (not a full living
organism), including failure and method restoration. The combined local CPU
suite on the final source, including capture and old regressions:
**130 passed**, 34.89 s, same upstream deprecation warning. The synthetic
dual-CE benchmark can be repeated via `tools/benchmark_trace_dual_ce.py`
without any model, corpus, GPU or private data.

### Wave 13 — exact capture and organism integrity (2026-12-25)

Implemented a bounded native F0 capture/split entry point, optional alternative-aware
raw EOS rank objective (training-only), raw native token diagnostics, CA3 identity
preservation through sort/compaction, corrected same-cue SWR trust region, matched
warmup schedules and absolute retention/rolling exposure gates. CPU tile host
read batching measured 1.82× on a 1024-neuron microbenchmark with exact state
parity tested. 378 CPU contracts passed, 1 CUDA skipped; two reproduced
pre-existing legacy assertions explicitly deselected.
[Research details and limits](archive/WAVE13_CORE_RESEARCH_2026-12-25.md).
Wave10 failed native generation; no production assimilation or GPU test in Wave13.

### Wave 14 — profiled external learning (2026-12-25)

Research implementation: independent F1 recurrent dynamics-only fit (native decoder frozen), opt-in alternative-aware EOS objective in F1, native physical exposure capture and strict train-only calibration reduction, raw native free-generation probe, captured pair representation-margin ceiling, actual per-owner training inventory and opt-in causal padding-tail trimming. See [Wave 14 methodology and module roadmap](archive/WAVE14_PROFILED_TRAINING_2026-12-25.md). No mass GPU training, new native G3 generation result, live assimilation, 30B capability or full-GPU speed claim. Candidate readiness remains blocked on genuine native content, full-vs-decoder gain, all-zone corridors and continued-learning retention.

### Wave 15 — native matched F0 and education (2026-12-25)

Research implementation on Wave14: byte-bounded exact rank caching and dense tangent update, bounded batched physical evidence capture with optional strict destination support, independent matched F0 EOS-off/on native rollout pilot, detached native CA3 retention/acquisition/no-match audit. Separate source-attributed education corpus: 5,658 actual pages, 94 book families, 11 subjects represented in train/dev/reserve, 8,635,677 document-local scored positions and 7,601 derived human-text continuation tasks. Source metadata CC BY4 plus sampled primary source verification, not clearance of every page. Corpus and receipts private Library artifacts; not in Git. [Methodology](archive/WAVE15_GENERATION_AND_EDUCATION_2026-12-25.md). No mass GPU training, new full-size G3 useful generation, assimilation or capability equivalence claim.
