# P0.1 — диагностика наблюдаемой хронологии входа

**Статус:** detached CPU diagnostic, не изменение inference/training. 9/9 синтетических тестов, 12/12 каналов нативной квитанции повторно вычислены точно. Один свежий уменьшенный untrained Flat owner, seed 71, 21 физических тактов, 27.36 s в однопоточном CPU запуске. Реальная наблюдаемая зависимость динамического состояния и uncommitted raw readout от внешней последовательности обнаружена; **выученная семантика, смена победителя и полезность нового признака не доказаны**. 

Исходник теста: [4aa429014f4a06ddc96b5140081389e98d477b6b](https://github.com/GitMaxer/lane1beta/commit/4aa429014f4a06ddc96b5140081389e98d477b6b), runtime package SHA256 `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. Исследовательский мотив: [web research notes, P0.1](https://github.com/GitMaxer/lane1beta/blob/96ea46350af03c21fe1544a76a5e9bbe133f243f/reports/research/web_research_20261228_1h/NOTES.md). Это не повтор CA3 A-only/mirrored discrimination из [faac4338](https://github.com/GitMaxer/lane1beta/commit/faac4338bbad254f16958f03cd658c78f7816f72) и не исправление его отрицательного результата. [Issue #44](https://github.com/GitMaxer/lane1beta/issues/44#issuecomment-8158161043) описывает ранее обученную панель, где q/CA3 не различались и большинство ответов совпадало; публичная квитанция не содержала всех исходных временных векторов, поэтому здесь получена новая наблюдаемая трасса, не реконструкция старой.

## 1. Математический контракт

Для последовательности **явно объявленных** source increments `d_t` сначала объединяются различные источники одного физического такта: `d_t = Σ_s d_{t,s}`. Ровно одна добавка в путь на наблюдаемый такт; порядок идентификаторов внутри группы только канонизирует FP64 суммирование, не добавляет intratick time. 

- `S = Σ d_t`; верхний треугольник `A_ij = Σ_{u<v}(d_ui d_vj − d_uj d_vi)`, т.е. удвоенная ориентированная площадь, не коэффициент без фактора 2.
- Streaming update `A ← A + S ∧ d; S ← S+d`; `A(UV)=A(U)+A(V)+S(U)∧S(V)` для соседних сегментов.
- Разворот наблюдаемых increments сохраняет сумму и меняет знак A; repeated mean даёт ноль математически. Нулевая площадь не доказывает тождество порядка/траектории: коллинеарные и иные level-two collisions существуют.
- `TV=Σ||d_t||_2`, `||A||_2/TV²` только если TV>0; A norm теряет ориентацию, знаки сохраняют подписанные компоненты и SHA. Все вычисления FP64 без переучивания.
- Missing physical tick (явное false) разрывает путь: никакого заполнения нулём/интерполяции, никакого cross-gap wedge или полного результата. Объявленный observed, но отсутствующая строка, дубликат source или тик вне coverage отвергаются. Наблюдаемый ноль допустим. 
- State trajectory из реально наблюдаемых `x_t` — это отдельный тип: successive `Δx_t=x_t−x_{t−1}`, первый sample служит anchor; нельзя суммировать уровень мембраны/CA3 как источник.
- 64D payload: 2016 FP64 area entries + 64-vector = 16640 B (16.25 KiB) без временных NumPy allocations и metadata; квадратичная память/арифметика, выше 64D цена быстро растёт (256D 32640 + 256 entries = 263168 B). Нет runtime внедрения.

Предыдущая фундаментальная база: [Chen 1957](https://doi.org/10.2307/1969671), [Király & Oberhauser 2019](https://www.jmlr.org/papers/v20/16-314.html), [Bonnier et al. 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/d2cdf047a6674cef251d56544a3cf029-Abstract.html). Эти работы обосновывают математический инструментарий, но не эффективность Lane и не биологическую реализацию подписи.

## 2. Нативный эксперимент

**Один** disposable untrained Flat, 4 columns × 256 neurons, coincidence SLL, seed 71, torch 2.16.0+cpu, numpy 2.3.5, один thread. Закреплены public GPT-2 BPE vocabulary/merges hashes (в receipt), без моделей/checkpoints/защищённых данных. Все 50,257 decoder IDs зарегистрированы штатным `ensure_tokens`; не обучены. Все learning flags, dialogue writes закрыты. До каждого arm тот же runtime hash (включая RNG), строгая штатная `evaluation_context(strict_content=True)` восстанавливает полный hash, chemistry tick и Mesh step counter. 

Внешняя последовательность **исследовательская интервенция**, не естественная prompt tokenization path: исходный текст `" red fox blue bird"`, идентификаторы [2266,21831,4171,6512], четыре native `get_vec64` FP32 вектора. Каждый вектор отдельно подан в настоящую `life.tick` (token_event default false, не выдуманная token-boundary маркировка); на каждое событие наблюдены self.action_context, точный frame.router_input, текущий CA3/EC и post-Mesh activity. Проверены chemistry == cortex global == Mesh last tick == frame tick, phase awake, ровно один Mesh step, новый hippo output и exact input match. Ввод не состоит из fabricated internal observations и не replay чужого checkpoint.

Три arm cold restore, одинаковые 4 физические внешние pulse ticks:
1. ordered BPE в исходном порядке,
2. reverse той же самой последовательности векторов, те же multiset, input norms multiset, одинаковая сумма и TV (round-off порядка норм), но отличающаяся позиция каждого вектора;
3. repeated mean: 4 одинаковых FP32 округлённых вектора. Контроль order-blind equal-sum **почти** (FP32 rounding остаток L2 4.165e-7), не контроль equal norm/energy/TV. 

Во всех arm дальше **тот же оригинальный** prompt и native `compute_stimulus_vec64`, штатный `_prepare_language_query(...fast=True)` (2 физических тика) и `_decoder_query`, затем штатный `_language_token_distribution(...mesh_recovery_extra_windows=0)` (1 наблюдённый физический тик). Не меняем тип подготовки, полюса или logits. Поскольку после внешнего pulse наблюдается реальная readout window, причинная граница ясна: только source order/shape интервенция, native state remains recurrent. Весь run 7×3=21 физических тактов, каждый arm rollback exact. 4 pulse ticks captured for source sign path; query prep 2 тика **за пределами** наблюдаемой source path; не выданы за наблюдённые source increments. Decoder distribution frame [7] совпадает с физическим coverage [7]. 

## 3. Измеренное

| Канал/метрика | ordered | reverse | repeated mean |
|---|---:|---:|---:|
| Source sum norm (64D) |15.11683606|15.11683606|15.11683610|
| Source TV |28.52597424|28.52597424|15.11683610|
| Source A norm |130.988374|130.988374|0|
| Source normalized A |0.160973|0.160973|0|
| Signed source A[11,25] |16.2615795|-16.2615795|0|
| Router source A norm (64D) |5.987964|6.058545|0.061318|
| CA3 consecutive state Δ A norm (128D, 3 differences) |58.318093|63.198101|0|
| Mesh consecutive state Δ A norm (256D, 3 differences) |37.379353|40.619708|32.793085|
| Native chosen decoder q | identical | identical | identical |
| Selected CA3 pole IDs | [] | [] | [] |
| Real distribution eventful | yes | yes | yes |
| Uncommitted raw top-1 ID |36883|36883|36883|
| Raw EOS rank (competition rank, tie count 1) |41063|42067|30902|
| Surface decision committed | no | no | no |

Actual raw ordered vs reverse source vectors have exactly equal FP64 sum. Offline signed-area reversal residual L2 2.965e-15, detached split→merge residual 2.270e-15, repeated mean detached area zero. All 12 actual trajectory channels exactly replayed from raw captured values; CA3/Mesh three actual differences each, not zero-padded fourth sample. Router nonzero area (0.0613) even in repeated identical external source; Mesh nonzero area with repeated source; these are good reminders that a recurrent organism's internal dynamics and observed source chronology are **not interchangeable**.

Relative to ordered (L2 and max abs from native receipt):

| Diagnostic | reverse L2 / max abs | repeated mean L2 / max abs |
|---|---:|---:|
| q decoder |0 / 0|0 / 0|
| final CA3 state|8.36660 / 1|7.68115 / 1|
| final Mesh activity|3.71125 / 0.671032|3.11797 / 0.685079|
| eventful real decoder read|0.305056 / 0.089677|0.622444 / 0.128090|
| native 50257 raw scores|0.865961 / 0.016819|4.107318 / 0.076646|

Ordered/reverse raw top-five IDs are identical; repeated mean changes lower ranks. No selected CA3 poles or recalled episodes on fresh untrained owner. Eventful distributions are available but not a committed token-generation action; no exact/EOS/accuracy claims. Source-only signed area is a detached **diagnostic**, never injected. Changes in CA3 and Mesh are actual native states, not proof either causes readout difference by itself; no isolating causal ablation. Could be position-dependent gating/recurrent history/randomness coupled to different routed inputs. Negative result remains: no changed top-1 in untrained panel, common q, no semantic evidence. 

## 4. Follow-up gate, no default activation

Replicate at least 3 independently initialized seeds, paired task families and matched order reversals preserving elementwise multiset; compare full true native trained checkpoints only where authorized, with frozen proof of lineage and unchanged snapshots. To test predictive value of the diagnostic, predeclare held-out order-sensitive families and compare scalar observables (sum, TV, per-step norm, time endpoint, source A signed components) via detached fixed capacity probe; sample enough trajectories for hold-out. Repeated-mean alone is not norm/energy-matched. Include native negative/control, dead/zero rows and true coverage gaps, no invented intratick order. Crucial gate is whether signed A adds held-out discrimination *beyond equal aggregate and variance/TV controls*, tracks actual native eventful score-margin changes and eventually real committed generation, without baseline retention or causality regressions. If q, raw score, and output remain invariant or order signal is only present in a detached probe, do not implement. Only after passing this gate consider runtime overhead, trained A/B family discrimination independent of existing CA3 work, then GPU/hardware (not tested here). 

## 5. Reproduction

Files in this directory:
- `source_chronology.py` bounded NumPy-only detached implementation.
- `test_source_chronology.py` 9 tests.
- `native_chronology.py` native diagnostic harness, exact clean pinned source required.
- `native_receipt.json.gz` raw actual input, router, CA3, EC, Mesh arrays (and Mesh event/source SHA and active zone/episode IDs), path summaries, actual q/poles, decoder read arrays, full score digests and metrics. Full score array not serialized, so offline replay verifies 12 trajectories and actual read SHA, not full logits. SHA256: `2e74c090eeb0d54ff8dd5442f4536be2ee9d1d85510365d0f26fc30d2ac30b43` (62531 bytes).
- `verify_receipt.py` no native runtime import; replays path+read digests from compressed data.
- `TESTS.txt` recorded local output.

From this directory (plain NumPy environment):
```sh
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_source_chronology.py
OPENBLAS_NUM_THREADS=1 python verify_receipt.py native_receipt.json.gz
```
For native replay use independent exact source checkout at pin, Python dependencies for project, separate BPE assets root with `data/gpt2/vocab.json` and `merges.txt` pinned by the script. From exact source root:
```sh
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
timeout 130s python /path/to/this/directory/native_chronology.py \
  --assets /path/to/public-assets-root --out /tmp/chronology.json.gz --seed 71
```
Native heavy command under bounded isolated single-thread root lease, no installed project changes. Timing includes initialization, strict rollback, full snapshot hashing and full vocab, not operator benchmark. No full-size trained model, actual GPU, hardware, CUDA, learned decoding, performance claims, or activation.

