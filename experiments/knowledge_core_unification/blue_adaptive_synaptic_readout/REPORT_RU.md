# BLUE — Adaptive Synaptic Readout & Temporal Cognition

**База:** shared `aa05ed1a466d3bafdaa805b7366ef921a59d864a` (RACR + NKB2), предыдущая Blue `dabe7358984b0e4802c08f463c647461609d8102`. Все исследования отдельными opt-in модулями. Shared и HKB Ultimate не меняются, HKB/GOA/ZAP не дублируем, штатный Flat/MESH/SLL/W не переписываем.

## Итог

Сделаны три структурно совместимых механизма: компактная временно-реляционная числовая лента; реальный immutable RACR role-lease в одном физическом окне; осторожная ASAP utility foundation с gate, отдельно от химии. Добавлен реальный predecode bridge роли + actual CA3 + временная лента, который пока **отказывается выбирать native action**. Это именно интерфейс к ядру, а не новый decoder.

**576 новых реальных Flat CPU ticks, 5 независимых owner seeds**: 360 (3 маленьких) +216 (два Coincidence с полным словарём 50 257); 156 teaching observations и 420 eval ticks, 42 декодерных окна. Все собственные HKB страницы приобретены actual lesson events, не заранее injected answer memory. 15 616 отдельных **component-sample ticks** (DendriticTree, GenesisSynapse, USNeuronPool, CorticalSynapticMesh), не суммировать с Flat. 53 focused unit tests (11 temporal +18 ASAP +12 role +12 component/bridge). Исторические receipts dabe735 переработаны offline, ноль новых физических тиков от этого replay. Все новые полноценные native outputs пока не содержат correct content: 0/42. Colab не предоставил активного авторизованного runtime, его программный коннектор в текущей сессии недоступен. Всё фактически измерено на локальном изолированном CPU PyTorch 2.16.0+cpu, NumPy 2.3.5. CUDA portable kernel готов, CUDA не запускался и T4 результат не заявляем. Никакого quota обхода.

## 1. Temporal-Relational Readout (64D)

`temporal_relational/`: одна и та же grounded tape по physical tick/zone, observed direct role label (или явное отсутствие), actual CA3 projection optional, без target в кодировании. Sum, fixed temporal bins, compact polynomial moments, context/role gating, random temporal control, directed local product и same-cost static product. Одна фиксированная ширина 64; shared coordinate partition 4×16, не четыре отдельных decoder inputs. Сравнение одинаковых 260 обучаемых ridge весов и FIT-only standardizer. Linear candidate family matched kernel products, pair family выделена отдельно; обычная raw sum дешевле, не скрываем.

| Detached held | Order accuracy | Timing SHIFT |
|---|---:|---:|
| sum_unit / sum_raw | 50% | 50% |
| moment4 | 100% | 89.45% |
| random4 | 100% | 75.39% |
| bin4 | 100% | 87.50% |
| directed_local | 91.99% | 94.92% |
| same-cost static_local | 90.62% | 89.45% |

8 worlds, 2048 HELD +2048 separate timing-shift rows, 1024 exact-identical-sum reversal pairs per split. Random temporal gate также достигает 100% fixed order; момент выигрывает на timing shift, не универсальная superiority. Directed local теряет часть amplitude accuracy (81.25% против 90.43% у static в shift). Role+CA3 synthetic context-order 89.06% /81.25% HELD/SHIFT vs 50% sum; fixed role permutation не хуже, canonical role superiority не утверждается. Данные и разделение заранее объявлены; не native semantics.

Actual historical replay: 24/24 real grounded/delta tapes exact streaming vs canonical batch, 6 исторических full-vocab physical pairs (3 owners), 192 actual basal joins уже измерены и перепроверены (не новые). Offline reversal second half relative L2: sum≈0, moment4 .367, bin4 1.047, role_context .214, directed .167. Это полезная разделимость, не correct tokens. Bounded `MomentStream`: 64 FP64 accumulators =512 B вместо 8192 B materialized numeric tape (8×2×64, 16× меньше накопительного буфера); 768 B immutable tables, 512 B transient zone workspace, исходный provenance отдельно. Равномерный scalar amplitude не нормализуется в единичный вектор. Не заменяем current W: смысл координат другой, понадобится controlled learning на квалифицированном owner.

### Оптимизация portable kernel

`component/moment_kernel_benchmark.py` — только zone-independent linear moment *после* actual grounded event/zone join; zone-dependent role/context gates так ускорять нельзя. Sum по зонам на уже grounded frame перед общей temporal contraction сокращает продукты 1024→512 per 8×2×64 window при том же number reduction additions 960; перестановка порядка float addition допустима только по tolerance. 24/24 реальных исторических tapes: both kernels FP64 max abs 2.78e-17, FP32 3.17e-8 vs canonical FP64; **не bitwise parity** поэтому exact path остаётся MomentStream. CPU one-thread 40 reps synthetic batches p50 µs dense→zone_first: B1 77.3→70.1, B16 255.8→120.6, B128 1578.5→516.1, B1024 13736.5→3110.9. Это локальный числовой kernel benchmark с materialized tables, не ускорение целого native tick, не hardware energy. CUDA device option требует реально доступного GPU; CPU preflight output честно cuda=false. [COLAB_RUN.md](COLAB_RUN.md) позволяет повторить испытание в авторизованном runtime без внешнего checkpoint.

## 2. Синаптическая и дендритная динамика

`component/component_apical.py`: действительные GenesisSynapse (32 global), DendriticTree 7 branches (32 local), USNeuronPool 64, CorticalSynapticMesh, одинаковые параметры/8 component steps. Вход — фактические ранее захваченные basal afferent waveforms dabe735, отдельные FIT owners 13231/37/41, CAL 13243/47, HELD 13253/59/61 (6 исходных owner-query windows, 4 component seeds =24 paired tests, не 24 новых native owner). Detached reversal второй половины после общего первого префикса, равные norms/input energy proxy, не новый физический Flat контрфактуал. Apical cue из уже завершённой first global wave, static temporal mean vs signed temporal moment vs permutation, та же cue norm и та же локальная схема. 8448 component-sample ticks including FIT gain calibration. При original scale=1, 24/24 distinct branch and soma, **0/24 spikes/MESH** во всех arms. В FIT только gain64 прошёл event-rate admission на каждом component seed; намеренно усиленный stress, не native amplitude. В stress 13/24 spike/MESH pairs в каждом arm, совпадающий 64D compact output различим в 13/24. Temporal cue изменил soma arrays 48/48 и часть plateau traces, но 0/48 spike/MESH arrays vs static. Простая модуляция apical порога не решила локальный nullspace.

Новая альтернатива `component_temporal_rotation.py`: один global stream всегда нетронут, а после first prefix local dendrite получает bounded **causal per-zone tangent rotation** от предыдущего фактического input. Rotates each 64D zone separately, ≤0.15 rad, сохраняет per-zone L2 и общий shape, не смешивает зоны и не подменяет исходное HKB h. Strong controls identity, static prefix anchor, matched-angle permuted history; одинаковые dimensions, 8 calls и те же fixed parameters, no new decoder. 7168 actual component-sample ticks CAL/HELD. Original-scale: branch and soma отличаются 24/24, все arms still 0/24 spikes/MESH. При **64× stress** SEL chronological-pair discrimination (not accuracy or language): identity 13/24; temporal 17/24; static 14/24; permuted 13/24. Temporal превосходит static в 2/4 component seeds, equal в 2. Это перспективная локализация пути, но поскольку при actual-scale spike gain нет, не включаем в organism, не усиливаем произвольно native дозу. Все реальные native afferents и данные сохранены отдельными исходными receipts.

## 3. Единый role-addressed Window + GOA/NKB2

`role_window/` использует существующий RACR `RoleWindow/role_session/plan_role_read`, а не второй HKB или новые веса. Единственный исходный lease действителен с самого первого wave. Input/source/lease.h и ZAP activation fingerprint обязаны совпадать, mixed-source с прежней activation или stale/revoked/foreign lease fail closed; ничего не переименовывается. RoleAdmission separately captures exact original page key/revision/page/event/field hashes + role/zone/lane geometry/original weight, original active zones, budget and epoch. В каждом физическом тике проверяются owner, revision, original activation and immutable inventory scope. Новый order только в существующих допустимых slots после реально наблюдённого first wave. Не форсируем dormant роли. При строгом RACR любая fallback недопустима, explicit deferred / undelivered отдельно. Generic whole-page scores отсутствуют у role routes, не синтезируем фиктивные resonance scores.

Точный small native 3 seeds 13271,13273,13279: **360 ticks**, 208/208 actual positive direct leased rows, 0 fallback/deferred, 26 one-window decodes, 32/32 actual basal joins (bridge fixture), 6/6 exact clock/no-op parity, 2/2 exact bridge parity, 0/26 content. Первые wave уже доставляют все 3 роли, second genuinely new role=0. Fixed unread/repeat/reverse matched per-slot actual budget 4/4 each, ни одного нового score/MESH differ. 20 пустых без EOS, 6 empty natural EOS. Синтетические guards отдельно проверяют deferred inactive, revocation between waves, altered geometry/weight, replace activation, callback mutation/oversize; реальные tiny tests не содержат естественно deferred route.

### Реальный bridge: полноценный словарь, CA3, role, temporal, один итоговый native read

`bridge/role_prefix_bridge.py` pure predecode adapter: strictly same input, lease source, activation, bank/revision/clock; factual direct delivery provenance and actual same-zone afferent bytes. Возвращает наблюдения и 64D numeric moments, candidate addresses/weights/past dose, observed local energy, deferred and unknown future natural active zones. Никакого промежуточного decoder score, target, inferred truth, новым route разрешения или native action. Missing actual afferent/tag явно отказ от этого trace. Numeric CA3 optional: только реально снятый q64, hash проверяется against the original Window; fixed axis diagnostic (не обученная semantic orientation); absence not synthesized from fingerprint.

Две новые Coincidence Flat 2×128, full 50,257 GPT2 seed13283/13289, **216 actual ticks** (56 teaching +160 eval). Same+mixed lease × clock / observe / bridge / unread_bridge. 4/4 exact native clock/observer/bridge windows, raw full-vocab score hashes, decision parity, exact rollback of owner/HKB.
- **128/128 direct actual positive role doses**, fallback0. **96/96 actual captured basal afferent joins** per tick/zone. 8/8 integrated physical prefix diagnostics include actual numeric CA3 pinned to native source, nonzero 64D moment L2 .68783–.73057, 12 tagged role events. Same+mixed traces retained separate provenance at first physical boundary; 512 B accumulator vs 4096 B first-wave 4×2×64 numeric tape, shared table 640 B. All candidates remain read-only: action=None, native_utility_qualified=false.
- Уже в первых префиксах каждая из 3 ролей доставлена. Всего 24 previous-positive candidate rows across 8 bridge arms; 0 new role after boundary. At exact per-slot matched dose 4/4 unread bridge vs normal bridge: 0 changed score. Никакой coverage win.
- Все 16 outputs немедленный пустой learned EOS, 0 correct content. Не qualified language receiver.

Combined actual role/window study: 576 ticks, 336 direct positive native doses, zero fallback; 128 exact actual captured basal joins, 10/10 ordinary mixed/same clock vs observed parity, 6/6 diagnostics-on bridge parity. Native physics done once; predictive ASAP remains closed. Адаптивный выбор не должен повторять только достижение уже доставленных ролей.

## 4. ASAP Foundation

`asap_foundation/`: новый conservative sequential policy. Выбор из допустимых address-specific 6 types; eligibility от lease/budget/observed specific lane, no duplicates; trained expected paired content/EOS improvement less cost, calibration on separate CAL-R source-clustered residuals, CAL-P policy activation and easy-case protection. Химия только feasibility/caution, не признаки ответа. Budget ceiling not quota-filling. Strong fixed2 same utility chooser on matched query allocation, random matched action, fixed1/2/3 unmatched reference. No target, hidden class, coverage or source ID features. Synthetic margin schema explicitly refuses physical envelope. No native weights trained from fake margins or mid-window decoding.

8 source-disjoint worlds, 1536 HELD rows per condition; scrambled/attenuated/low-energy are alternate observations of the same held cases. Diagnostic adaptive nominal 977/1536 vs same-controller fixed909 and random861 at same 1725 abstract work; CAL permits7/8; actual registered CAL-policy 963 vs904 and863 at **1705 same budget**. Simple diagnostic 639/644 vs single641/644 (strict FAIL); complex338/892 vs matched272/892. Scrambled CAL-policy 856 vs862 matched fixed and872 single: distribution shift breaks value model. Attenuated884 vs871, low-energy926 vs887 at equal work. Full fixed2 1194/1536 at 3072 work, not compared as equal budget. These are deliberately action-sensitive simulated observations, no native ticks and no semantic qualification. Existing actual dabe735 26 first prefixes read: 208 positive deliveries, 64 page-labelled/144 source fallback (not direct role authority), only 6 actual grounded FF available. Real role-prefix bridge does not accept synthetic scores and always refuses native decision.

## 5. Next integration boundary

Do not duplicate HKB Ultimate, role leases or train a second GOA. Receiver status: [RECEIVER_AUDIT_RU.md](RECEIVER_AUDIT_RU.md). Need an actual carrier-independent native positive receiver with a restorable complete owner + necessary components, same-first differing lexical suffix and natural EOS, OLD preservation. Existing Y575 positive scaffolds/source-only campaign insufficient. Do not copy private checkpoint or train upstream again merely to obtain positive sample.

When available: same parent states and exact full 50257 outcome; learn local specialist and compact temporal feature on source-disjoint FIT paired gain-minus-cost, then CAL/HELD with no target access, fixed depth same controller, route/actual dose/tick equal comparators, retain all prospective assignments and actual spend. Start with fixed depth and role lease, demonstrate meaningful continuation; only then adaptive extra compute. Afferent/role order, amplitude and CA3 now traceable, MESH decoder remains one final projection. No report claims new semantics from hash changes, separate component stress or synthetic score gain.

## Reproduce / archive

All files >50 KiB aggregate JSON archived losslessly as `.json.xz`; decompress in disposable copy with `find . -name '*.json.xz' -exec xz -dk {} \;` before original per-directory SHA256SUMS verification. The publication manifest checks exact archived bytes; standalone subreports include original exact SHA256. No upstream private raw W/checkpoints. The two full bridge receipts store aggregate role metadata/hashes, not model matrices or serialized organism. Earlier native receipt data used for components comes from published Blue dabe735 own fixtures. 

```sh
export PYTHONPATH=/path/to/aa05ed1:/path/to/this/role_window:/path/to/this/temporal_relational:/path/to/this/bridge:/path/to/this/component
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -v -s temporal_relational
python -m unittest discover -v -s asap_foundation
python -m unittest discover -v -s role_window
python -m unittest discover -v -s component
python -m unittest discover -v -s bridge
python bridge/native_role_bridge_probe.py /path/to/assets_root --seed 13283 --output /tmp/bridge13283.json
python bridge/verify_bridge_receipts.py bridge/bridge_13283.json bridge/bridge_13289.json --output /tmp/bridge_metrics.json
# Old published Blue dabe735 receipts:
python component/component_apical.py /path/to/blue_single_physical_window/receipts --output /tmp/apical.json
python component/component_temporal_rotation.py /path/to/blue_single_physical_window/receipts --output /tmp/rotation.json
python component/moment_kernel_benchmark.py --receipts /path/to/blue_single_physical_window/receipts --release /path/to/blue_single_physical_window --device cpu --output /tmp/kernel.json
```
