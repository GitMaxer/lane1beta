# BLUE ASAP — Stage 2: полный нативный словарь и отдельная CA3-волна

Истинный `Flat` и Coincidence MESH, базовый `ziwago/` tree `cadfc16ff6c8ab05f25287ca7455eddc26a9dc3e` из `b919dcfc`. CPU Torch 2.16.0+cpu, NumPy 2.3.5. Официальные GPT2 vocab / merges совпали с ранее закреплёнными SHA256; все 50 257 токенов зарегистрированы. Физические владельцы 2×128, seeds 13061 и 13063. Два ответных токена + естественный EOS запланированы, необязательный max3. Два wave native stock обучения, 24 lessons на владельца, фиксированное обучение spiking/hippocampus/dendritic/onset. 6 знакомых комбинаций в новой форме, 3 новые комбинации на владельца. Словесные цели не присутствуют в prompt. Plain corpus intentionally synthetic; no natural language skill claims.

## Проверка

На одном обученном владельце четыре строго read-only arms: stop, reread, CA3 second wave, matched-sham. Без изменения CA3; его реально переданный `q_vec` в `_language_token_components` берётся как отдельный второй вход в штатный `life.present` **после** первого физического чтения, с `token_event_at_start=False`. Не HKB routing, не новый поиск факта; только предложение об уточнении контекста CA3. Sham отражает orthogonal component исходной CA3 волны относительно первого cue, сохраняет norm и angle. Семафоры `evaluation_context`, точное checkpoint rollback и без нового токен-события. Пиксельных или синтетических фаз нет. Все кадры объединяются по итерации одного токена в исходном временном MESH перед единым native decoder predict, полного словаря. Уже существующий native runner `run_native_generation_probe` верифицирует физические кадры, решение и EOS; дополнительный `verify_full_vocab.py` проверяет парность начальных физических волн, budgets, matched sham, score hashes. Все 50 257 score values вычислены нативно, сохранены их хеши (не массив полного словаря). Никаких внешних окончательных токенов, EOS forcing, teacher при чтении, голосования волн или отдельных декодеров. Физический budget ровно 4+4 на каждое дополнительное окно, но не заявлена абсолютная FLOP/энергетическая эквивалентность.

## Результат

| Arm | Exact complete /18 | Natural EOS /18 | Empty /18 | First window events /18 | Actual evaluation ticks |
|---|---:|---:|---:|---:|---:|
| stop | 0 | 18 | 18 | 18 | 122 |
| reread | 0 | 18 | 18 | 18 | 194 |
| CA3 second wave | 0 | 18 | 18 | 18 | 194 |
| matched sham | 0 | 18 | 18 | 18 | 194 |

Train 672 ticks, eval 704 ticks, total **1376** distinct physical CPU ticks (688 on each owner). 18/18 exact first-wave input, frame hash, chemistry and spike count; 18/18 matched angle/norm sham, all four full vocabulary score hashes distinct in 18/18 root cases. 72 native score hashes. Thus measurable differentiation but 72/72 empty natural EOS. Three additional arms spend the same 194 ticks, but 59% more *query* ticks than stop and no semantic benefit. 6 novel combinations and 12 known-form rephrasings both 0 exact per arm. No acquired response retention can be assessed in this exact panel, not evidence that knowledge never exists. Contextual refinement is not a qualified operation.

All extra per-owner second-wave event counts: 13061 reread 53 / CA3 53 / sham 53; 13063 38 / 38 / 47. ATP pool mean falls by ~0.00042/~0.000535 on the new window, differences between matched arms negligible at this scale. This is measured internal ATP pool, not measured electrical energy. Physical-window CPU wall-clock medians separately saved per seed, not a production speed benchmark. No claim that varying transmitters changes correctness; DA/NE/HT observed and not overwritten. A baseline capable of discriminative free acquisition is required before training adaptive stopping policy. Stop no-op remains appropriate given observed negative benefit, not a learned cognitive skill.

**Combined Stage 1 + 2: 2468 actual native CPU ticks on 9 separately initialized owners.** 1092 9-tok fixture + 1376 full-vocab. They do not form independent replicas of the same benchmark; keep denominators separate. Stage 1 detached controls and physical parity available in [REPORT_RU.md](REPORT_RU.md). A/B/C full separate synaptic/dendritic physical pathways still not exposed by native interface; shadow routing cannot prove independence. 

## Reproduction

```
# actual pinned source and official GPT2 data in assets/data/gpt2/
export PYTHONPATH=/path/to/native/source:/path/to/cpu/torch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python full_vocab_ca3_refine.py /path/to/assets --seed 13061 > full_vocab_13061.json
python full_vocab_ca3_refine.py /path/to/assets --seed 13063 > full_vocab_13063.json
python verify_full_vocab.py full_vocab_13061.json full_vocab_13063.json
```

The `native_refine_probe` helper calls the late operation `hkb_tile` due to stage-1 naming, but the stage-2 `actual_ca3` provider always returns the actual live CA3 query and never calls any HKB bank or target. Evidence in `arms.ca3_second_wave` IDs; no HKB claim. 

Next gate before broader compute: qualify independently acquired native free answers using previously proven native training protocol, then design separate source-preserving synaptic and dendritic entry APIs. Require a positive action-specific counterfactual over no-op and matching cost control at the same owner; only those operation receipts may enter ASAP FIT/CAL. Compare depth only vs operation + depth plus strong fixed-op; don't optimize by held EOS or spike alone. None of the new mechanisms is enabled globally.
