# BLUE — Single Physical Window: ordered resonance transport / MESH

**Источник экспериментов:** `multidimensional@5ea4a3a269727281ff765782e7d5ad7544fd349d`, native tree `f1ecf8d7dc31b2fcd125f223ab84ad3a0280f9c3`. В последующем shared `cb88132cf4f1c679a95855fa80796c53ec6f01e1` добавлен opt-in слой role-addressed coordinates; прежние native пути не изменены. Работа BLUE не переписывает HKB, не дублирует GOA, не усложняет ASAP, не включает production mechanism.

## 1. Физическое окно, не несколько презентаций

Ранее `native_lane_extension.py` вызывал `life.present` для двух последовательных волн внутри одного NKB Window. Новый `physical_window.py` сохраняет **один штатный Integrated.present**: наблюдатель выполняется только после реального возврата его `life.tick`. Ровно 8 настоящих token ticks, граница после 4-го; один onset, оригинальные frame objects в исходном порядке поступают в одну штатную проекцию SLL; NKB Window.finish вызывается один раз в существующем Flat. Нет дополнительных Window, раннего finish, промежуточного выбора токена, нового внешнего сигнала, forced route, нового учителя или decoder override. Вне эксклюзивного read-only evaluation / своего текущего CB Window / fixed full span код отказывает. Временные owner-local hooks восстанавливаются в finally. Это **опытный seam**, не изменение native default.

`PrefixReceipt` — immutable, отдельный от Session.windows. Содержит owner/position/start/boundary, source, HKB fingerprint + revision, CA3, ordered Resonance rows (record, zone, fields, interactions, score, weight), каждый настоящий frame и ledger реального afferent. Не теряет тик при отсутствии Mesh-tag: None явно записывается как None, не как пропущенный тик. Для каждого lane фиксируются исходные geometry bytes, её норма, исходный и применённый веса, источник/страница/роль/interaction tile/зона/физический tick, точные base/afferent/delta bytes, requested dose, фактическая норма delta и local energy. Состояние после первой волны заморожено; последовательность orig frames проверяется по identity и точным байтам перед decode. Нет преждевременного сложения или повторной нормализации **в транспорте**; существующий нативный порт сам нормализует направление и задаёт dose. Отдельный эксперимент с относительной амплитудой ниже. Источник lane — происхождение входа; final Mesh zone tag не устанавливает уникальную причинную принадлежность каждой клетки HKB-факту. Протокол provenance не даёт authority признать гипотезу фактом.

После границы разрешены только фиксированные контрольные операции, не обучаемый ASAP:
- **observe** — no-op; «stock» в этих receipts — обычный CB port с той же HKB, но без внутреннего наблюдателя, не отсутствие HKB.
- **reverse_order** — изменить только последовательность прежних lane в текущей зоне, не переписать page, geometry или вес.
- **unread_first / repeat_prefix** — стабильно приоритизировать ещё реально не доставленные lane, либо повторить прежние временные slots при том же реальном clock. Только положительный actual dose засчитывается как delivery. Неактивную зону не форсировать.
- **relative / permuted_amplitude** — исходный вес × относительная L2-норма raw tile; permuted sham перераспределяет коэффициенты. Ни один вес не превышает исходного, geometry bytes не меняются. Первая версия не гарантирует равную фактически полученную дозу.
- **balanced_relative / balanced_permuted** — исправление: на проспективных slot оставшихся 4 ticks подбирается ограниченный вектор weight × raw norm, масштабированный общим верхним cap; sham переставляет ровно тот же набор эффективных весов только при одинаковой кратности slots. Сумма запланированных весов идентична, один и тот же budget. Реальный basal norm, chemistry и sparse route измеряются (не предполагаются равными). Пер-слотовая амплитуда намеренно разная, поэтому в этой панели сравнивается total dose per actual zone отдельно от strict per-slot matched sham. Не объявляется правильной универсальная физическая шкала HKB.

## 2. Реальные CPU эксперименты

8 независимых Flat owner seed, 5 маленьких (2×32, 9 зарегистрированных токенов) и 3 Coincidence (2×128, **50 257 зарегистрированных токенов**, официальный GPT2). 384 тренировочных тика потребовались только для наблюдаемых source/page events; не квалификация обученного организма. В каждом получены 2 HKB pages. 1300 eval ticks, итого **1684 реальных Flat CPU ticks** (отдельно 1040 token-frame ticks/130 декодерных окон, 260 prefill/prepare ticks). Все native evaluation scopes откатаны, HKB fingerprint неизменен. PyTorch 2.16.0+cpu, NumPy 2.3.5, CUDA нет. 13/13 focused regressions. Один ранний пробный запуск отказал из-за нашего слишком строгого требования explicit hippocampal=False при штатном read-only None; исправлен, незавершённый опыт не включён в числа.

| Seed | Width | Vocab | Physics | Paired queries | Purpose |
|---|---:|---:|---:|---:|---|
| 13231 | 512 | 9 | 260 | 4 | relative norm & order |
| 13237 | 512 | 9 | 260 | 4 | independent repeat |
| 13241 | 256 | 9 | 260 | 4 | page-width control |
| 13243 | 512 | 9 | 260 | 4 | unread vs repeat |
| 13247 | 512 | 9 | 260 | 4 | unread repeat |
| 13253 | 512 | 50257 | 128 | 2 | actual Coincidence afferent join |
| 13259 | 512 | 50257 | 128 | 2 | balanced amplitude |
| 13261 | 512 | 50257 | 128 | 2 | independent balanced amplitude |

**Точный no-op parity 26/26 pairs**, 208/208 соответствующих token frame IDs и payloads, одинаковый native port receipt и score / feature hashes, одинаковая генерация. В восьми-тактном окне всегда один token event и одна native projection. Всего 2080 native delivery rows (включая baseline), 1664 из них имеют отдельную полную проверенную byte capture, все ненулевые. Для Coincidence **384/384** локальных port afferents побитово совпадают с фактически использованным `ZoneEventFrame.zone_afferents[zone]` на том же tick. Для остальных 1280 captured rows post-column trace не активирован; не утверждаем его равенство. Max ошибка measured delta norm vs requested dose 3.16e-9, направление residual <9.76e-9 FP32. Физическая амплитуда и origin действительно дошли до локального входа, а не только до detached хеша. Raw byte payload на окно (без Python overhead, временный diagnostic) 27 904 B tiny и 53 504 B Coincidence; не новый долгосрочный HKB. Это debug capture; хеширование банка на каждом tick и CPU byte capture не оптимизированы для GPU latency.

### 3. Не только хеши, но не семантическая победа

Все 130 free выводов (100 маленьких + 30 full-vocab) — немедленный пустой learned EOS; **0 content exact**, ни один владелец не квалифицирован на самостоятельную генерацию. Никаких новых claims об осмысленности.

| Сравнение | Assigned first-token pairs | Strict actual per-slot dose matched (5%) | Total per-zone dose matched (5%) | Различные full score hashes | Различия в MESH arrays |
|---|---:|---:|---:|---:|---:|
| reverse order vs observe | 26 | 24 | 24 | 15 (13 matched) | 13 (11 matched) |
| unread vs repeat | 8 | 8 | 8 | 0 | 0 |
| original relative vs permuted | 14 | 1 | 3 | 3 (0 strict matched) | 2 |
| balanced amplitude vs permuted | 4 | 0* | 4 | 4 | 0 |

*Balanced amplitude intentionally redistributes per-slot dose; не выдавать сравнение суммарных доз за совпадение каждого физического входа. Max фактическое расхождение total dose per zone в 4 balanced парах **0.386%** (при зафиксированном 5% допуске). Все assigned cases входят в знаменатель; совпавшая фактическая доза — дополнительная механическая подпанель, не способ исключить неудачные реакции. Все потраченные тики остаются в ledger.

- Unread priority дал **64 новых lane deliveries vs 0** при repeat, в одном и том же штатном present, 8/8 matched. Но естественный clock уже доставил те же 64 новых lane, а scores и actual MESH не изменились. Не вводить искусственный новый проход только ради coverage.
- Reverse на 24 strict matched парах изменил 13 полных score hashes и в 11 реальные MESH arrays; в полном наборе 41 final tags changed. На больших Coincidence owner изменённый hash MESH может быть лишь FP32 мелочью (L2 около 1e-6), не новый спайковый смысл.
- Первоначальная попытка относительных амплитуд не прошла matched-dose сравнение. Balanced сравнение улучшило бюджетную идентификацию: 4/4 total-zone matched, **спайки, MESH activity, final source tags и zone weights идентичны** между relative и permuted во всех четырёх случаях. При этом afferents, 516D features и full-vocab score hashes различаются во всех четырёх. Chemistry не битово одинаковая после вмешательства; не утверждаем полную причинную изоляцию всей физиологии.

### 4. Локализация: нормализованная сумма скрывает temporal origin

`grounded_replay.py` независимо восстанавливает реальные captured bytes в `ZoneEventFrame` для точного upstream `grounded_zone_trace`. Это offline analysis, не новый физический тик и не подмена live декодера. В четырёх balanced парах actual per-tick mass × local afferent trace различается с L2 **0.04357–0.08904**, native pooled 4-bin trace L2 0.02179–0.04452. При одинаковых MESH arrays/tags разница именно в реально доставленных afferents; операция trace читает эти два входа. Штатный afferent-direction block `u = normalize(field.sum(dim=(0,1)))` тоже различим, но лишь L2 **0.00209–0.00474**. Другие блоки native SLL содержат temporal population/rate; не утверждаем, что весь decoder инвариантен к порядку.

Отдельный чисто математический array reversal второй половины фактического trace (не меняем tick IDs, не кормим его native физике): ordered trace L2 меняется на 14.57–17.60 в balanced cases, а точная FP64 сумма по zone/time остаётся равной (0). Это конкретный локальный bottleneck: если новый GOA-контекст доставил независимые резонансы с равной суммой, один текущий afferent block не сможет отличить их порядок. Не следует просто увеличивать число тиков или складывать резонансы раньше. Следует сохранить `event[t,z,role,record]` provenance и временную амплитуду, дать physical MESH и grounded trace обработать ordered contribution, затем квалифицировать **один** native readout на независимом owner.

## 5. Стык для объединения с NKB-2

Read-only PrefixReceipt можно подать upstream GOA / role-local planner **после** реально завершённых первых ticks. Никакого synthetic prior в NKB Session.windows, никакого второго live Window. В shared cb881 NKB2 `plan_role_read` пока planning-only, source leases отдельно от M. Следующий инженерный шаг: проверить exact role/page lease → local lane/value/weight → immutable first-wave evidence → остающиеся естественные зоны и factual admission/refusal → реальные subsequent ticks → одна MESH/SLL проекция. Граница может быть узким opt-in штатным observation callback внутри Integrated.present; данный код доказывает seam через owner-local experiment. Сначала no-session/stock exact parity и сохранение old fixed owner, затем meaningful distinct lexical pair + natural EOS при реальном same owner snapshot. Upstream Y575 квалификация с lexical chart положительна, но chart carrier ещё не устранён и cold restore private checkpoint не проверен; **не дублирую чужое обучение, не использую закрытый snapshot**. ASAP пока не расширяется.

## Воспроизведение

Python 3.12.16, Torch 2.16.0+cpu, NumPy 2.3.5, exact checkout 5ea4a3a. На CPU, без quota обхода. Все prompts и HKB источники здесь синтетические специально для transport test; полные W и runtime checkpoint не публикуются. Архивы `receipts/` содержат наши собственные lossless physical byte receipts (сжатые), агрегаты и полный provenance, не приватные upstream данные. SHA256SUMS для публикации.

```sh
export PYTHONPATH=/path/to/pinned/checkout:/path/to/this/folder
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -v -s . -p test_physical_window.py
# 13231,13237 width512; 13241 width256. 13243,13247 width512 --extended.
python run_native.py /tmp/wave_fixture --seed 13231 --width 512 --output /tmp/13231.json --raw /tmp/13231_raw.json.xz
# 13253 ordinary; 13259,13261 --balanced. Exact GPT2 asset hashes in full_native.py.
python full_native.py /path/to/assets_root --seed 13259 --balanced --output /tmp/13259.json --raw /tmp/13259_raw.json.xz
python verify_wave.py receipts --output /tmp/verified.json
python grounded_replay.py receipts --output /tmp/grounded.json
```

Запуск verify не требует нативного обучения. `METRICS.json` — проверенные агрегаты, `grounded_replay.json` — actual array-level observations. Общая ветка и main не изменяются.
