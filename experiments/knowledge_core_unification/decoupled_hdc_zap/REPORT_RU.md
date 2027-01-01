# Decoupled Hyperdimensional Knowledge & Adaptive Zone Activation — SYNARCH

**Статус:** исследовательский opt-in. Не замена активного HMT/Flat/HKB, без новой production-квалификации. Подготовлено на `multidimensional` HMT14 (`1f7c2c91686a3701b5ee939dba569efe0181380a`). Зафиксированный исходный нативный `ziwago/` не меняется. Протокол [PROTOCOL.md](PROTOCOL.md).

## Почему новый механизм

BLUE (`6bac45cd84adcdad6d9e2420f44b452a5c1ae3c2`, [отчёт](https://github.com/GitMaxer/lane1beta/blob/6bac45cd84adcdad6d9e2420f44b452a5c1ae3c2/experiments/knowledge_core_unification/blue_zone_activation/REPORT_RU.md)) обнаружил реальный bottleneck: после B все 119/119 исходных пар различимы, у C только 40/59 и 44/60 уникальных пар очищенных CA3-векторов, по восемь неоднозначных межклассовых групп в каждом владельце. После общей химической поправки B дал 54/119 content + native EOS, A/C по 48/119. У всех 7/23 новых комбинаций нового контекста: перенос не квалифицирован. Это предшествующий эксперимент BLUE, не наш новый native результат.

Приложенный SYNARCH ZIP SHA256 `025ff1244e7ebb0b1f8a8b4fd9b457fc9608f54bd332a684549f5a5ee93946df`: 16 миров, 8 held. При 512D/24 записей hybrid64 clean/noisy 89.6/76.2%, external64 90.6/69.8%; при 512D/64 — 57.4/38.2% vs 60.9/30.5%. Упрощённая ассоциативная память без Flat. Выгода по шуму не означает обратимость или отсутствие перегрузки. Использован точный штатный HMT source SHA256 `d716b858ffec2a524b8e5892ceb4373d62db949667a0fb1d6947a3819af0c6be`, тот же в ZIP и нашем стенде.

Предлагаем разделить геометрию, активацию и накопление опыта. Зона — управляющая область вычисления, не семантическая ось. У каждой гипотезы собственный h; временный оператор только читает нужные поля. После CA3 подробные свидетельства должны идти к дендритным ветвям отдельно, а не превращаться повторно в один CA3 cue. Штатный CA3 остаётся владельцем аттракторов, адресов и эпизодов.

## Реализация

- `geometry.py`: неизменяемый bytes-backed `Knowledge`, `Layout` из трёх положительных чётных размеров суммой 64; выбор целых Fourier-пар по ролям из настоящей HMT64. Локальные обратимые повороты и permutations, семантически не равные трансляции в коннектоме. `GeometryComposer`: независимые direct field slots + ordered relational TensorSketch slots (одна D-ширина, не 2D); отключённые поля/пары действительно не вычисляются. CountSketch и rFFT/irFFT. Возвращаются явные метрики операций и карта слотов; исходный h не переписывается. Sketch не даёт точного восстановления адреса.
- `zap.py`: отдельные текущий h/контекст, предыдущие trace и sparse g, наблюдаемая нормализованная химия и лимит зоны. Causal forward выдаёт маску и веса; учится от последующего наблюдения, bounded update, проверяет привязку настоящей квитанции, возраст и issuer, не может авторизовать запись фиктивным fixed-control. `remember=False` не копит разрешения на запись. Формула бюджета — экспериментальная, не нативный ATP расход.
- `hkb.py`: отдельные контекстные записи, независимые payload и per-field/relational resonance, возврат списка кандидатов, не их среднего. Локальная append/revision с родительской identity, отказ при перегрузке или нарушении evidence/protection. Никаких скрытых эвикций; обучающий вызывающий код отвечает за подлинность физиологического evidence. Это **per-record** bank, память растёт с числом записей, не равнобюджетная замена нативного Walsh-HKB. Для контроля фиксированной ёмкости отдельный `capacity_panel.py`.
- `native.py` / `native_audit.py`: только disposable owner и explicit opt-in; диагностика независимых гипотез после CA3 в реальном нативном дендритном пути, ветвевые вычисления и ограниченная upstream поправка. Не выбирает target token и не подменяет штатный hippocampus, Mesh или EOS. Независимые 64D tiles — пока compatibility bridge, а не доказанная общая обученная координатная система. Сравнение early-mix с равным числом ветвевых операций. Нативный результат требует отдельного CI receipt.

## Новый matched-capacity panel — выполнено на CPU NumPy

8 ранее не использованных здесь миров (16301…16363), 64 различных синтетических HMT запроса, 8 зон с намеренно противоречивыми назначениями payload. 384 контекстных наблюдения на владельца обучают один причинный ZAP, 512 held query/zone случаев на владельца, все руки используют **один и тот же** замороженный route. Это контролируемое изучение оператора, не автономное извлечение ролевых полей или фактов. Случайные адреса canonical 8×5 в native HMT, не полный native BPE. A — stock-like HMT rotations + сложение, B — signed-permutation смесь 64D, C — separate fields, H — C + sketch half width. У A/B тоже learned gate, сильный контроль; не утверждаем точное end-to-end воспроизведение stock.

Route top1 3881/4096 (94.75%), top2 coverage 4031/4096 (98.41%); 3072 observed route updates. Чтение каждой зоны отдельно, full 64-value dictionary; при top2 выбор между гипотезами по weighted resonance, а не среднее страниц. Top2 coverage выше, но это **не** гарантирует recall лучше top1. На 512D/24 H top1 1424/1536 clean, top2 1418/1536; шум 1332/1536 против 1319/1536. Permuted learned-route control 34/1536 clean, oracle 1507/1536.

| D / load | A clean/noisy | B clean/noisy | C clean/noisy | H clean/noisy | n/arm |
|---|---:|---:|---:|---:|---:|
| 256/8 | 483/465 | 483/477 | 483/470 | 484/479 | 512 |
| 256/24 | 1142/864 | 1179/864 | 1178/856 | 1154/925 | 1536 |
| 256/64 | 1443/956 | 1391/914 | 1421/933 | 1405/1064 | 4096 |
| 512/8 | 484/484 | 484/484 | 484/483 | 484/483 | 512 |
| 512/24 | 1426/1296 | 1424/1273 | 1424/1295 | 1424/1332 | 1536 |
| 512/64 | 2563/1808 | 2602/1792 | 2557/1799 | 2481/1876 | 4096 |

По C → H noisy +4.49 p.p. при 256/24, +2.41 при 512/24, +1.88 при 512/64. Clean -1.56, 0, -1.86 p.p. соответственно. 512/64 H сохранил 2466/2477 прежних правильных после редактирования известного значения, само редактирование успешно 6/8; C 2542/2552, edit 4/8. 256/64 H лишь 3/8 успешных правок. Изменение проверяет точную операцию вычитания старой известной ассоциации и добавление новой (не неизвестное обучение); прочие семь страниц побайтово неизменны, но соседние факты могут пострадать. Не повышать нагрузку без отказа или локальной консолидации.

**Ресурсы:** 8 страниц × D × FP32 = 8192/16384 bytes, равны по всем рукам; dictionary 65536/131072 bytes; h на запрос 256 bytes. ZAP parameters 5536 bytes/owner, trace+previous weights 352 bytes. Фиксированные карты A/C 22528/45056 bytes, B 24256/46784, hybrid 11904/23168 (меньше direct, но не полный RSS). Для HKB per-record массива считается отдельно `64D key + D payload` на запись, плюс metadata/операторы; equality его памяти с compressed page **не заявлена**. `capacity_summary.json` — сырые per-world/arm counts и замеры CPU; `verify_capacity.py` перепроверяет агрегаты, знаменатели, matched page bytes, read counts, отказ production. Структурный verifier не доказывает сам факт исполнения.

## Источники и границы

TensorSketch Pham & Pagh (KDD 2013): sketch tensor product посредством CountSketch и FFT, не точное полное внешнее произведение. Ошибка kernel зависит от ширины. [Статья](https://www.rasmuspagh.net/papers/tensorsketch.pdf). Resonator networks мотивируют независимую recurrent factorization, но новая система не реализует дословно этот алгоритм [Frady et al.](https://arxiv.org/abs/2007.03748). Теоретический capacity VSA/скетчей не гарантирует ёмкость текущей композиции [Clarkson et al.](https://arxiv.org/abs/2301.10352).

## Запуск

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M=experiments.knowledge_core_unification.decoupled_hdc_zap
python -m unittest discover -s tests -p 'test_decoupled_hdc*.py' -v
python -m "$M.capacity_panel" > /tmp/capacity.json
python -m "$M.verify_capacity" /tmp/capacity.json
python -m "$M.geometry_benchmark"
python -m "$M.native_audit" --native > /tmp/native.json
```

Native `torch` отсутствует в локальной среде. CI `Decoupled HDC ZAP` выполняет отдельное actual Flat qualification на CPU и сохраняет receipt. Нативный контур остаётся opt-in даже при успехе; без отдельного проверенного артефакта результаты не считать полученными. Ни одна synthetic accuracy не является новым навыком или доказательством free generation.

## Геометрическая квалификация (16 миров)

[geometry_summary.json](geometry_summary.json): 8 exploratory + 8 held independent seeds, шесть 64D layouts, пять операторов, 256/512D, 120 групп. Canonical SDR source, конфликтные контексты и reversed roles; comparison strong flat signed и RFF; невиданные комбинации измеряют чтение известного object code, не приобретение новых фактов. Severe = по две из пяти адресных координат заменены во всех восьми модулях каждого поля. Умеренный шум насыщен около 100% и не позволяет оценить превосходство.

| Held severe | D | Flat signed | C direct | Hybrid | Tensor-only |
|---|---:|---:|---:|---:|---:|
| 24/24/16 | 256 | 83.20% | 86.52% | 83.40% | 86.33% |
| 24/24/16 | 512 | 91.60% | 90.43% | 91.41% | 91.80% |

22/22/20 direct/hybrid severe: 90.62/87.30% при 256D и 92.38/94.14% при 512D. 20/20/24: 88.28/88.09% и 93.55/92.97%. На 256D 24/24/16 max false cosine mean direct .759 → hybrid .579 → tensor .424, flat signed .504: ни один кандидат не доминирует все controls. 20/20/24 direct .672/hybrid .545; больше контекста снижает часть hard-negative collisions. Tensor-only не имеет object-only key. Поэтому не фиксируем распределение; сохраняем 24/24/16 как зарегистрированный baseline, 22/22/20 и 20/20/24 — кандидаты для следующего независимого native сравнения, не выбираем победителя по held.

2048 kernel pairs across 16 seed: exact *hashed* outer vs FFT abs max 3.33e-16; RMSE истинного tensor kernel m43 .1522, m85 .1069, m256 .0622, m512 .0452. Фактическое ускорение FFT против explicit hashed accumulation неодинаково для малых полей; никаких общих заявлений о GPU energy. CountSketch optimized scatter/bincount с сохранением duplicate hash semantics. 256D hybrid single-key CPU medians (31 repeats): 0/1/2/3 active fields 34.98/60.43/139.13/249.63 µs; 0/48/123/256 computed coordinates, 0/0/2/6 forward FFT calls. 0 fields всё равно формирует reserved zero output. Не считать timings общей производительностью организма.

## Причинный ZAP и защитная память (8 других synthetic worlds)

[zap_summary.json](zap_summary.json), 4 зоны × 8 записей, 256D per-record payload + 64D h, 128 fit episodes/seed, 40 held episodes/condition/seed. 320 clean + 320 noisy per arm. Контролируемый causal setting: контекст истории информативен, current-only слабее. Точно те же learnable dimensions и fit labels у recurrent и context-only; equal zone budget. Context-only clean/noisy 124/118 из 320; recurrent direct 246/245, recurrent hybrid 246/245, shuffled history 59/59, random direct 89/89, oracle 320/320. Recurrent noisy победил context-only на всех 8 seed; это test of causal architecture, не evidence of real natural-context distribution. Hybrid top1 не выиграл у direct в этом панели, дополнительные FFT дороги (5440 operator calls и 16320 inverse FFT на каждый 320-case condition). 1920 h identity checks. Accepted acquisition 28/32, 4 отказа unselected; low-confidence 32/32 denied; сохранено 256/256 protected records и 256/256 old oracle reads; 28/28 admitted new oracle reads. Это структурно защищённый append-only store; не доказывает нативный критерий causal credit или реальный навык. Роль актуального ZAP: управлять вычислениями и сохранять конкурирующие контексты, а не изменять геометрию.

Budget round-half-down/up via `floor(max_active * ATP * (1-.75*ADO)+.5)` (normalized observation, bounded 0..max_active) tested low/high ATP. Frozen routing after fitting has 0 pending/issued receipt array bytes; train-time registry bounded. Не заявлять равенство total RAM.
