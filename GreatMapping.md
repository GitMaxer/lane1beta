# GreatMapping — проверяемая карта архитектуры Ziwago18

**Схема на 27 ноября 2026 г. Граница MeshVectorFrame и снимок ветви описаны в §93. Карта шести медиаторов и проверенный путь фазового DA приведены в §94.**
**Назначение:** зафиксировать фактическое устройство текущего организма: владельцев модулей, рабочие и условные связи, входы/выходы и расчёты, режимы обучения/генерации/сна, а также границу между кодом, вызванным модулем и доказанным эффектом.

Документ описывает активный runtime `ZiwagoOrganism` и вызывающий его `ZiwagoBiologicalSNNAssistant`. Изолированные `ziwago/v1_spec` и `ziwago/v2_spec`, архивная `CorticalHierarchy` и legacy-ветви перечислены только там, где они важны для границ архитектуры. Они не считаются частью активного языкового пути без отдельного call-site.

Разделы 40–50 сохраняют датированные аудиты и измерения предыдущих code snapshots. Текущую production-схему языка задают разделы 1–3, §51 и §§92–93; текущий language-state контракт — `mesh-contextual-v3-mesh-vector-256-rate-profile`. Результаты §92 относятся к предшествующему `mesh-contextual-v2-rate-profile` decoder и остаются историческим измерением; §93 фиксирует новую геометрию и контракт без утверждения полезной генерации.

## Как читать статусы и доказательства

| Маркер | Значение |
|---|---|
| **Создан** | Экземпляр есть в конструкторе или восстановлен из состояния. Само по себе это не означает вызов. |
| **Подключён по коду** | Между модулями есть явная передача данных или вызов в конкретной ветви. |
| **Вызов наблюдался** | Профиль/отчёт зарегистрировал исполнение функции в определённом сценарии. Не доказывает полезный эффект. |
| **Эффект измерен** | Есть сравнение выходов, изменение состояния или причинный контроль. Указаны сценарий и ограничения. |
| **Не доказан / не измерен** | Наличие кода есть, но полезный эффект на held-out или в живом чекпоинте не установлен. |
| **Не вызывается в основном пути** | Объект или функция существуют, но стандартная v20-ветвь до них не доходит либо guard закрыт. |

Под «основным путём» ниже понимается `ZiwagoOrganism` с `IntegratedOrganism` и contextual mesh decoder. `use_ngrams` больше не переключает production-генерацию на параллельный token scorer. Результаты тестов малых состояний не выдаются за качество генерации; новые изменения wiring пока не обучались и не измерялись runtime.

## 1. Архитектура целиком

### 1.1 Три контура одного организма

```mermaid
flowchart TD
    USER[Запрос / диалоговые пары] --> WRAP[ZiwagoOrganism: композиционный владелец]
    WRAP --> CORE[ZiwagoPureSynapticDialogueOrganismV14<br/>текущая реализация flat.py]
    WRAP --> GENESIS[Genesis / grounding / граф знаний]

    CORE --> ENCODER[GPT-2 BPE + Compositional VSA<br/>50 257 токенов → 64D]
    ENCODER --> QUERY[64D запрос и контекст префикса]
    QUERY --> BA44[BA44AttractorSyntaxBridge<br/>кадры / syntax context]
    QUERY --> READOUT[DendriticPlateauMatrixReadout<br/>8 192 NMDA-признака]
    QUERY --> TDR[TDR TokenCandidateIndex<br/>разрежённый address context]
    BA44 --> MESHIN[64D mesh input state]
    READOUT --> MESHIN
    TDR --> MESHIN
    QUERY --> MESHIN

    MESHIN --> LIFE[IntegratedOrganism<br/>clocked orchestration]
    LIFE --> CHEM[OrganismPhysiology<br/>единственный владелец времени и химии]
    LIFE --> THAL[TRN + ThalamusFO/HO + ContextualActionGate]
    LIFE --> SON[SONReflectiveColumn + GlobalWorkspace + MetaHead]
    LIFE --> HIPPO[DualHippocampus<br/>episodic Hippocampus + Laplace/indexer]
    LIFE --> MOE[SparselyGatedCorticalMoE<br/>16 columns × 1 024, top-2]
    MOE --> MESH[CorticalSynapticMesh<br/>zonal spikes × local/global chemistry]
    MESH --> SPIKE[SpikingLanguageLoop<br/>temporal population decoder]
    SPIKE --> TOKEN[Единственный token output]
    TOKEN --> USER
    TOKEN --> QUERY

    LIFE --> REPLAY[Replay queue / episodic credit]
    CHEM --> SLEEP[AWAKE → NREM/SWS → REM]
    REPLAY --> SLEEP
    HIPPO --> SLEEP
    SLEEP --> MOE
    SLEEP --> READOUT
    SLEEP --> HIPPO

    GENESIS --> GROUND[SourceGroundingAuthority]
    GENESIS --> ONTOLOGY[EmergentOntologicalRoleDiscovery]
    GENESIS --> GRAPH[CorticalRelationalWorldGraph]
    GRAPH --> DREAM[CrossDomainIsomorphismDreamer<br/>limited REM graph pass]
```

Схема показывает основные владельцы и потоки, а не утверждает, что каждый узел одинаково участвует в каждом токене. В актуальном P1.2 inference использует один и тот же полный `IntegratedOrganism.tick()` во всех случаях; уверенность и состояние задают бюджет повторных ticks, а не состав активных подсистем.

### 1.2 Владение состоянием

| Владелец | Что содержит | Как связан |
|---|---|---|
| `ZiwagoOrganism` (`organism_core.py`) | Композиция core, world graph, ontology, authority, chemistry gate, dreamer, confidence calibration, sleep hook и checkpoint schema | Создаёт `core_organism`, затем вызывает `enable_integrated_organism`; хранит расширенное состояние Genesis. Это не наследник core. |
| `ZiwagoPureSynapticDialogueOrganismV14` (`organism/flat.py`) | Токенизатор, 64D encoder, MoE cortex, readouts, BA44, spiking projector, химия и генератор токенов | Языковое и спайковое ядро. Историческое имя класса не означает, что используется старый v14 runtime. |
| `IntegratedOrganism` (`organism/integrated.py`) | Биологические часы, реле, action gate, replay queue, гиппокамп, interoception, limbic, GW/meta/criticality и sleep telemetry | Владеет вызовами живых подсистем и продвигает тот же `core.chemistry`. Не создаёт отдельную копию химии. |
| `OrganismPhysiology` (`organism/physiology.py`) | Молекулярное/метаболическое состояние и фаза сна | Единственный владелец `tick/time_ms`, передаёт `modulator_bundle` в `IntegratedOrganism` и кору. |
| `SparselyGatedCorticalMoE` (`cortex/moe_cortex.py`) | 16 колонок и их синапсы/нейронные состояния | Вызывается `IntegratedOrganism`; передаёт `combined_spikes`, `combined_l5_drive`, gates и активные expert IDs языковому циклу. |
| `DualHippocampus` (`memory/dual_hippocampus.py`) | `episodic=Hippocampus`, temporal/index structures, CA3/semantic associations, retrieval arbiter | Обновляется на каждом полном `IntegratedOrganism.tick()`, в том числе при однотиковом inference budget; хранит language payload и trace-метаданные. |

Текущая версия внешнего организма в `organism_core.py` — `20.0`; внутренний сериализуемый core сообщает `runtime_version=19`. Это номера wrapper/schema/runtime, а не две конкурирующие рабочие архитектуры. Старый `integrated=False` больше не возвращает «голую» кору: `IntegratedOrganism` включается всегда, а `integrated` оставлен для совместимости и выбора старого формата снимка.

## 2. Ресурсы и пространственные контракты

| Модуль | Размеры / состояние | Потребитель и смысл |
|---|---|---|
| GPT-2 BPE | Vocabulary 50 257, EOS ID 50 256 | Поверхности предложения, обучающие targets и декодирование ответа. |
| `CompositionalVSABPEEncoder` | `n_base=2048`, `n_sdr=2048`, 8 модулей, 5 активных позиций на модуль, `d_out=64` | Получает токены/текстовые последовательности и даёт корковый вектор/SDR. `get_vec64(token_id)` использует кэшированные 64D token vectors. |
| `SparselyGatedCorticalMoE` | 16 колонок × 1 024 нейрона, `n_in=64`, 7 дендритных ветвей, `top_k_active=2` | 64D relay/sensory vector → sparse cortical states, spikes и L5 drive. |
| `DendriticPlateauMatrixReadout` | `d_vec=64`, `d_dend=8192`, окно позиций по умолчанию 64 (переменная `ZIWAGO_POSITION_WINDOW`) | Candidate scores дают top-16 weighted token-vector cue для mesh input; сами scores не выбирают output token. |
| `PredictiveCodingCorticalReadout` | `token_embed[50257,64]`, `w_readout[256,50257]` | Не участвует в production token route; отдельный PC output удалён из языкового обучения. |
| `SpikingLanguageLoop` | 4 временных bins × 128 latent populations + 4 rate features; `w_projector[516, token-columns]` | Сохраняет нормированное направление temporal pattern отдельно от абсолютного rate-profile; единый local CE decoder даёт credit encoder и mesh-синапсам. |
| `BA44AttractorSyntaxBridge` | `d_vec=64`, синтаксические frame/connector state | 64D structural context до mesh; post-score candidate bias в production выключен. |
| CA3/readout episodic banks | Sparse semantic poles, `w_swr_dend_out`, per-token active columns, episode payload | Отдельны от языковой памяти кандидатов TDR и от `DualHippocampus.predicted_next`. |

Семь уровней/ветвей дендрита `CorticalColumn.dendrite` и 8 192-мерная NMDA-плато-матрица — разные механизмы: первая живёт внутри корковой колонки и обрабатывает её ток; вторая кодирует локальный языковой контекст и считывает token columns. Не следует считать их одним «дендритным декодером».

## 3. Как проходит запрос и выбирается следующий токен

### 3.1 Подготовка запроса

1. `encode_text(prompt)` превращает текст в BPE IDs.
2. `compute_stimulus_vec64(ids)` сводит их к 64D контекстному вектору; `_prepare_language_query()` может наложить разрешённые pole/role-binding операции. При стандартном core `use_ngrams=False`.
3. Внешний `ZiwagoOrganism.generate_response()` запускает `EmergentOntologicalRoleDiscovery` на запросе и передаёт bindings внутрь binder. `ContentFormComposer` исключён из production generation path; API явно возвращает `enabled=false`, чтобы fallback-контент нельзя было принять за ответ модели.
4. Production `pure_neural_generate_response()` всегда использует stateful neural beam, чьи token distributions вычисляются `_language_token_distribution()` через полный learned mesh vocabulary. `use_ngrams=True` записывается в `legacy_ngram_request`, но не переключает production на архивный scorer. Низкий CA3-резонанс и passive grounding report не блокируют обычную генерацию. App-level identity/history, teaching и graph actions остаются именованными командами вне core token route.

### 3.2 Контекст до mesh и полный decoder vocabulary

На шаге `t` BA44 вычисляет из `q_vec` и уже сгенерированного префикса `syntax_context` и `syntax_state` (включая stack depth, readiness закрытия и состояние предиката родителя). `syntax_context` входит в 64D state до `life.present()`; `modulate_snn_candidates()` не вызывается в production.

TDR строит разрежённый address context по пересечению SDR (Pool A), cosine проекции (Pool B) и episodic evidence (Pool C). Budget/Pool A/Pool B задают размер только этого контекстного набора. Rank support превращается в weighted superposition token embeddings; telemetry помечает `role=mesh_context_address` и `decoder_whitelist=false`. Химия может менять context budget, но не выдаёт candidate score и не резервирует EOS.

Output vocabulary задаёт полный `SpikingLanguageLoop.token_ids`. TDR отдельно выбирает bounded набор `DendriticPlateauMatrixReadout` columns для дешёвого контекстного cue. Этот набор не обязан совпадать со словарём temporal decoder: mesh получает полный `token_ids` напрямую, поэтому shortlist не отсекает выходные токены.

BA44 stack state также задаёт минимальное число dwell ticks: открытая рамка — 2, корневая позиция — 1. `present_fast()` и `present()` вызывают один и тот же полный organism tick; меняется число повторов, а не состав подсистем. Top-k ensemble удерживается внутри одного presentation dwell согласно фазе organism router.
### 3.3 Дендритный языковой readout: точный путь

Вектор 64D нормируется. `wave_state(q,traj)` даёт recurrent-wave state `h_prev` и след уже испущенных токенов `s_emitted`. Затем текущая дендритная feature-функция в `readout_math.py` вычисляет:

```text
h_cur = normalize(0.80 * roll(h_prev, 1) + 0.20 * normalize(v_cur))
q_rem = normalize(q - 0.35 * s_emitted)
b1 = roll(v_prev1, 2) * roll(v_cur, 1) * h_cur * q_rem
b2 = roll(v_prev2, 3) * roll(v_cur, 1) * roll(q_rem, 4)
b3 = v_cur * h_cur * roll(q_rem, 2)
b4 = roll(v_prev1, 1) * h_cur * q_rem
d_nmda = normalize(square(top32(relu(normalize(concat(b1,b2,b3,b4)) @ w_basal_branch))))
```

`pos_idx` сохранён интерфейсом, но для этой текущей вычислительной ветви абсолютная позиционная фаза заменена recurrent wave; комментарий в `ReadoutMath` прямо указывает, что `pos_idx` здесь не используется. Это отличие от старого positional key и от v1/v2 reference specs.

Далее `ReadoutMath.readout_components()` считает sparse dot products только по ненулевым строкам `d_nmda` и выбранным token columns:

```text
base = d_nmda · w_dend_out
core = 0.35 * (d_nmda · w_core_dend_out)
swr  = 1.15 * max_pole_cosine(q, w_swr_poles) * (d_nmda · w_swr_dend_out), если max cosine > 0.90
bank = router_residual_bound * tanh(bank_router.predict_sparse(q, d_nmda, candidates))
readout = logit_scale * (base + core + swr + bank)
```

В текущем кодовом срезе readout scores, включая `w_swr_dend_out`, вычисляются для TDR-адресованного контекстного набора и используются только до mesh: top-16 softmax-weighted token embeddings образуют 64D cue. При отключённом TDR диагностический путь может вычислить полный readout. Отдельного apical token-logit feedback после mesh нет. Сам `readout_components()` контракт и его локальная математика сохраняются; изменена его роль на production boundary.

### 3.4 Корковые зоны, mesh и temporal token decoder

`_language_token_components()` формирует один 64D input state из `syntax_query`, последнего токена, readout cue, episodic memory cue, TDR address cue и confidence-weighted CA3 cue. Сумма нормированных источников передаётся в `life.present()`; это контекстная суперпозиция до зон, а не сумма token-score голосов.

`SparselyGatedCorticalMoE` выбирает top-2 зоны из 16. Каждая `CorticalColumn` содержит feed-forward/recurrent/feedback `GenesisSynapse`, пирамидальный нейрон, inhibitory/glial mechanisms и 7-уровневый дендрит. Эффективный вес синапса вычисляется как `w_eff = (w_slow + w_fast) * mask * u_syn * stp_gain`. Каждая зона отправляет отдельный raster и свой химический snapshot в `CorticalSynapticMesh`; mesh квалифицирует и конкурирует за spike events с использованием локального ATP/ADO, общего release gain и ACh-modulated recurrent retention.

`SpikingLanguageLoop` читает последовательность `ZoneEventFrame.mesh_activity`, сохраняет порядок dwell ticks и сводит время к 4 bins. Нормированное направление `4 × 128 = 512` latent features конкатенируется с четырёхмерным абсолютным rate-profile; `w_projector[516, token-columns]` оценивает полный learned vocabulary. Local CE обновляет token projector, latent encoder и mesh links; дополнительные rate-кредиты возвращаются к тем же временным популяциям, а затем через eligibility — к sparse mesh synapses. Readout/PC/EOS logits не складываются с mesh output.

`OrganismPhysiology` остаётся владельцем временного и химического состояния. DA/ACh/NE/5-HT, ATP/ADO и другие медиаторы передаются в зональные синапсы/нейроны и mesh actuators; chemistry не масштабирует готовый logits vector и не добавляет EOS offset. `chemistry_path_policy` и PC token-head удалены из нового language training scope.

`use_ngrams=False` — production route. Запрос включить n-grams отражается в `legacy_ngram_request`, но не меняет основной генератор.
### 3.5 Где находится память относительно word decoder

Здесь есть три разных вида памяти:

| Система памяти | Содержимое | Как попадает в слово |
|---|---|---|
| Языковые dendritic banks / active token columns | Ассоциативный query-to-token вес и recurrent-wave context | Top-16 score-weighted token-code cue входит в mesh input. |
| CA3 poles + SWR apical bank (`w_swr_dend_out`) | Полюса и эпизодические token targets/следы | Readout включает SWR contribution в cue; output logits после mesh не получает apical fallback. |
| `DualHippocampus` | EC/DG/CA3/CA1 эпизоды, концепты, последовательности, episode epochs, language payload, cortical traces | Recall превращается в Pool-C/TDR context cue до mesh; он не голосует отдельным token logit. |

TDR здесь остаётся адресным/context механизмом, а не самим хранилищем эпизодов. Разделы 40–50 фиксируют прежнюю shortlist semantics; новая граница показана в §51.

## 4. Жизненный цикл `IntegratedOrganism`

### 4.1 Полный такт

`IntegratedOrganism.tick(core,x)` делает в текущем порядке:

1. Латчит отложенный replay priority MetaHead.
2. Продвигает единственный `core.chemistry` на 1 ms с прошлого cortical load, calcium, ошибки/novelty, attention и input drive; получает bundle transmitter/energy/phase/f_mod.
3. При смене фазы вызывает внешний `ZiwagoOrganism._on_sleep_phase`; на NREM tick вызывает gated SWR sampling.
4. Вычисляет plasticity gate (`training_active`, learning flags и `f_mod > 0`), меняет sensory input на ноль во сне; при наступившем NREM replay interval может выбрать high-priority cue.
5. `ContextualActionGate` получает прошлые action context/evidence и modulators; `bg_release` входит в ThalamicHO.
6. TRN получает сенсорный ток плюс L6 feedback и AST priority; его gate управляет ThalamusFO. FO relays sensory input, HO — L5 feedback. Их комбинация умножается на higher-order gain и criticality gain.
7. LimbicSystem читает relay/L5/free-energy и может прибавить signed valence к phasic DA. DualHippocampus получает relay, ACh, adenosine и concepts; novelty DA также может добавиться к phasic DA.
8. Таламический relay + broadcast/AST routing bias поступают в MoE с organism context (volume chemistry, ATP/ADO, plasticity state). MoE шаг выполняет neuron/synapse/dendrite/STDP/dynamic-routing работу.
9. Обновляются сенсорная/метаболическая нагрузка, L5/L6 feedback, SON reflection, GlobalWorkspace/MetaHead, criticality, interoception. Homeostatic regulator вызывается по расписанию, когда накоплено достаточно измерений.
10. Если текущий такт обслуживает replay cue, только указанные активные колонки и их tagged `w_ff` могут перенести часть fast trace в slow weight.

### 4.2 Однотиковый inference и адаптивная цена

После P1.2 `present_fast()` — короткий бюджет полного пути: он вызывает один `IntegratedOrganism.tick()` при закрытой пластичности. Action, TRN/thalamus, hippocampus, limbic, workspace/meta-control, chemistry и MoE не пропускаются. `present()` повторяет тот же полный tick по adaptive dwell planner; число ticks ограничивается полезностью дополнительного вычисления и доступной энергией.

В обычном языковом generation `_language_token_components()` задаёт бюджет на каждом кандидате: normalized pre-cortical entropy, DA и ATP влияют на число полных ticks, а открытая синтаксическая рамка удерживает минимум два. Это устраняет переключение набора подсистем между уверенным и трудным токеном. Латентность полного пути пока не измерена после изменения; старые fast/full сравнения нельзя считать оценкой текущего маршрута.

## 5. Обучение: что обновляется и где

### 5.1 Обычный языковой тренинг

`train_wave_with_neuromodulator_reward(pairs, wave_idx, training_modules)` принимает только train pairs, response content без EOS, минимум два response IDs и резервирует позицию для learned EOS. Целевая последовательность для обучения создаётся как `response_ids + [EOS]`. Стандартный loop обучает на gold-prefix; это не scheduled sampling.

На каждой паре вычисляются query/response 64D vectors, reward prediction error/quality reward и живой chemistry bundle. При нулевом допустимом `f_mod` обучение может быть заблокировано, это отражается в `physiology_blocked_pairs`; положительный фальшивый floor из legacy ветви не заменяет активный интегрированный gate. Token loop вызывает соответствующие локальные правила и накапливает telemetry для updates, norms, errors, feature activity и shortlists.

Доступные language training scopes (пять; `joint` — default):

| Scope | Что непосредственно обучает | Чего сам scope не доказывает |
|---|---|---|
| `dendritic` | `w_dend_out`/protected core token-position responses; их scores становятся input cue для mesh | Не доказывает свободное обобщение на новые surfaces и не выдаёт token output напрямую. |
| `spiking` | Temporal mesh encoder, `w_projector` и eligibility-credit updates разрежённых mesh links | Ненулевой update count без temporal population activity не доказывает полезный decoder. |
| `ba44` | Наблюдённые в gold training text connector surface transitions и локальные connector weights | Не обучает полностью UD frame state/PUSH/POP policy. |
| `onset` | Onset pair и archived n-gram transition tables | Production decoder не использует отдельную n-gram candidate route. |
| `hippocampus` | Episode store / provenance / replay traces; один language payload на episode end | Recall превращается в input cue, а не в отдельный token vote. |

Ролевая онтология (`EmergentOntologicalRoleDiscovery` → `ThetaGammaRoleFillerBinder`) дополнительно обучается outer wrapper только при `joint` scope. Для изолированных arms она исключена, чтобы боковой learner не загрязнял модульный контроль.

### 5.2 Chemistry — управляющий процесс

`measure_living_state()` читает прошлый spike raster и apical error/loss/routing, формируя activity, spike count, novelty, attention, stress и drive. `OrganismPhysiology.advance()` интегрирует DA tonic/phasic, ACh, NE, 5-HT, oxytocin, cortisol, eCB, NO, zonal ATP/ADO, VLPO и process-S. Химия эволюционирует из измеренного состояния и времени, а не заменяет языковые веса.

Главный learning gate:

```text
f_mod = 0, если phase != awake, организм не awake,
        mean(zone_atp) <= theta_energy или process_s >= sleep_threshold
иначе f_mod = max(0, alpha_da * DA + beta_ne * NE)
                 * max(0, 1 - kappa_ecb * eCB)
                 * phi_cort() * mean(zone_atp) * min(1, energy_ok)
```

`chemistry_actuation_enabled` управляет реальными zonal/synaptic/mesh actuators; отдельный logit-level chemistry policy больше не является частью нового language core. Нейромодуляция влияет на путь обработки через локальные параметры зон и recurrent mesh state. Эффект на полезность генерации для новой архитектуры не измерен.

## 6. Память и сон — фактический путь

### 6.1 Что записывается в эпизод

`IntegratedOrganism.record_credit()` при awake/learning записывает cue и active column pre-activity в replay queue с приоритетом, основанным на loss и confidence (и опциональном MetaHead replay priority). Когда включено `store_hippocampus`, `DualHippocampus.store_episode()` получает EC/DG/CA3 output, concepts и language payload. Для language episode сохраняется target/query и post-activity trace каждой активной cortical column. Наборы разных поколений checkpoint могут не иметь traces; их нельзя считать доступными для cortical REM sprouting.

### 6.2 NREM/SWS — перенос, консолидация, pruning

Путь сна в текущем runtime начинается от того же измеренного `OrganismPhysiology` и its phase transition. При entering NREM создаётся phase report. Каждый NREM tick считывает гейты SWR: в коде порог глобального adenosine `>= 0.55`, ACh `<= 0.40`; попытка делается только при первом перекрытии условий, не более одного SWR-вызова за cycle. Replay получает отдельный `language_replay_write`, который обучает апикальную episode-bank `w_swr_dend_out`; legacy `cortical_write` callback в этом вызове равен `None`.

Вторая, отдельная консолидационная запись — tagged replay из `IntegratedOrganism.replay`: она относится к действительным cue-tagged синапсам feed-forward `w_ff` выбранных колонок. При default `replay_transfer=0.1`, cue-active & tagged & connected mask условие обязательно; доля fast weight добавляется в slow, фактически переданная часть вычитается из fast, tag очищается.

При переходе NREM→REM в live `SparselyGatedCorticalMoE.consolidate_sws()` посещает все columns и их `w_ff`, `w_fb`, `w_rec`. Для синапса код переносит долю `w_fast` в `w_slow` с tag/spindle gain и ограничениями, обновляет SI/metaplastic protection и вызывает structural pruning; sprouting явно выключен. Отдельно language basal `w_dend_out` получает global homeostasis multiplier `0.992`; CA3 apoptotic poles ремонтируются; shield переносит protected reservoir в долгосрочную часть. Это несколько путей консолидации с разными матрицами, а не одно действие на всех весах.

### 6.3 REM — старо-новая рекомбинация и новые cortical links

`Hippocampus.rem_recombine()` подбирает свежие эпизоды (`epoch==0`) и старые (`epoch>=1`); до десяти пар в live runtime. Отличие концепт-клеток усиливает выбранность; при различных concepts semantic graph получает `+0.35` в каждую сторону (с потолком 2.0), CA3 sequential association обновляется, salience консолидируется, эпизоды стареют. `interleaved_pairs` — число hippocampal fresh↔old pairs, не cortical writes.

Production REM отдельно передаёт индексы свежих/старых эпизодов в `moe_cortex.sprout_rem_links()`. Если у обеих сторон есть traces, общий column получает recurrent `w_rec` link по old→fresh co-activity; pruning выключен, лимит — 64 новых связи на колонку на пару с защитой потолка плотности. Это active REM cortical learning route. Она отличается от legacy `cortical_bridge_fn(chimera_ec,error)`: callback не передаётся, так как chimera vector не содержит token-aligned target и не удовлетворяет контракту recurrent co-activity.

Отдельный `_rem_dream()` регистрирует в `CrossDomainIsomorphismDreamer` группы `asserted/verified` world graph edges (до 8 графов, 6 узлов, 24 сравнения). Это другой REM-механизм, не тот же cortical sprouting. В v20 checkpoint path источник графов пока не гарантирует ненулевой вход.

## 7. Внешние Genesis/assistant-модули: связи и статус

| Модуль | Фактическая связь на текущей архитектуре | Статус / ограничение |
|---|---|---|
| `EmergentOntologicalRoleDiscovery` | Запрос → role bindings → binder; outer joint training регистрирует schemas/role transitions | Подключён и вызывается; влияние на held-out text quality отдельно не установлено. |
| `ThetaGammaRoleFillerBinder` | Извлечение slots из prompt и arcuate token-pointer map; применяется перед токенным rollout | Подключён; эффект зависит от наличия выученной map/совпадения candidate surface. |
| `ContentFormComposer` + `ThetaGammaSpikingPhaseMultiplexer` | Реализация сохранена для offline-экспериментов; `ZiwagoOrganism.generate_response()` её не вызывает | Не участвует в production generation и не создаёт текстовый fallback. |
| `CorticalRelationalWorldGraph` | Ingestion/recording, synthesis, counterfactual and authority grounding; потенциальный вход для REM dreamer | Вызовы существуют. Для REM измеренный graph registration/pair count был нулевой; современный v20 knowledge ingest call path остаётся задачей. |
| `SourceGroundingAuthority` | Добавляет source records, валидирует exact/support relations; в обычном `chat()` оценивает ответ после декодирования | Grounding в `chat()` — пассивная диагностика (`enforced=false`), не меняет action, текст, shortlist или обучение. Source-backed ingestion и отдельный document-QA режим сохраняют собственные evidence-контракты. |
| `DynamicNeuromodulatoryBCMGate` | `run_ziwago_v19.py` и assistant evaluation используют `evaluate_neuromodulatory_gate` для допуска/награды | Вызов наблюдается в экспериментальном runner, но не является текущим главным модулятором learning rate `flat.py`; active learning rate — `f_mod`. |
| `TwoCompartmentLarkumMicrocircuit` | Создаётся при Genesis; `step_microcircuit()` в assistant-коде вложен под `if not hasattr(self.organism, "life")` | Для текущего unified runtime с `life` ветвь закрыта; не считать частью обычного v20 token/learning path. |
| `MDThalamusSynapticSpeechActRouter` и legacy basal-ganglia speech-action block | Существуют в assistant legacy branch; рядом с Larkum под условием отсутствия `life` | Не подменяют активные `IntegratedOrganism` TRN/FO/HO/ContextualActionGate. Отдельной связи с основным token logits нет. |
| `CrossDomainIsomorphismDreamer` + `KnowledgeDistillery` | Assistant analogy route; `_rem_dream()` регистрирует assertion graph families | Функционально вызывается, но измерение 20.11 дало 0 registered graphs / 0 pairs; вызов без graph input не считается активной консолидацией знаний. |
| `BA10CounterfactualInterventionSimulator` | Выбирается только для counterfactual query, строит graph intervention; authority проверяет симуляцию | Условная ветвь assistant, не используется при обычном next-token decoding. |
| `BidirectionalMeaningClosureVerifier` | Объект создаётся и сериализуется | Отдельного production call-site по текущему поиску не найдено; живые grounding checks идут через authority/core verifier. |
| `SyntacticValenceWaveGenerator` | Инициализируется, может получать bootstrap imprint, экспортируется/восстанавливается | Не найден в обычном свободном token loop; не считать основным decoder. |
| `EmpiricalConfidenceCalibration` / `IndependentHypothesisSleep` | Confidence estimate в assistant; гипотезы/сон для assistant branch | Условная outer функция. Не следует путать `IndependentHypothesisSleep` с активным фазовым циклом `core.life` и SWS/REM. |
| `document_ranker` | Инициализируется как `None` | Выключен. |

### Граница спецификаций v1/v2 и архивной коры

`ziwago/v1_spec` — изолированный эталонный пакет; тест handoff проверяет отсутствие импорта organism. `ziwago/v2_spec` — самостоятельный research/diagnostic implementation и экспериментальный runner, который может импортировать v1 metrics/state, но не `flat.py`/`IntegratedOrganism`. `v2_spec` не выбирает токены в основном SNN, а v1/v2 acceptance scores нельзя интерпретировать как score живого `BA44AttractorSyntaxBridge`.

`CorticalHierarchy`/`hierarchy.py` — архивный путь. Текущий SWS/REM работает с объектами активного `SparselyGatedCorticalMoE`; отдельный объект hierarchy не создаётся в основном контуре.

## 8. Снимок / checkpoint / restore

`ZiwagoOrganism` экспортирует core runtime, MoE, `SpikingLanguageLoop`, outer Genesis state и RNG. Core snapshot исключает/отдельно сериализует большие subsystem trees, чтобы не копировать их лишний раз. `load_runtime_state()` применяет обновлённые runtime fields в уже сконструированные объекты; outer checkpoint envelopes различают schema. New persistent object field requires lazy initialization or explicit `apply_restore_migrations()` report; отсутствие field в older snapshot нельзя молча трактовать как отсутствие механизма.

`checkpoint_path=None` означает fresh organism; автоматического fallback к защищённому v18 master нет. Главный мастер с SHA, указанным в `AGENTS.md`, неприкосновенен. Не все measurement scripts реконструируют полный organism: REM EC probe, например, читает episode tensors без restore/изменения модели, а измерения module-map были сделаны на свежем runtime в своём ограниченном сценарии.

## 9. Что удалось подтвердить

### 9.1 Прямо измеренные связи и результаты

| Связь / механизм | Измерение / тест | Что можно заключить | Ограничение |
|---|---|---|---|
| Chemistry → pathway logits / candidate policy | Review run 20.11: в одном контрольном состоянии on/off сохранили одинаковые argmax и top-5. После sleep cycle и дополнительного химического сдвига argmax изменился `).` → ` G`; `readout_logit_delta=0.0691`, `cortical_delta=0`, `pc_delta=0.00104`. Learned policy on/off argmax не менял. | Разделённые readout/PC пути могут менять decision в отдельном состоянии; learned 4×3 policy в этой проверке решения не изменила. | Два состояния не дают общего эффекта на held-out generation. Эффект не приписывать learned policy. |
| Chemistry policy learning | Пилот: 123 local CE updates, сумма update norms `0.048650`, weight norm `0.023972`; gains `[0.99715,1.00368,0.99919]` против `[1,1,1]` в policy-off. | Параметры реально изменялись. | В измеренной паре argmax не изменился; правильность модерации не обучалась отдельным reward signal. |
| BA44/frame classifier | Обучено 217 123 примера; validation accuracy `0.8493`, macro-F1 `0.5663`, POP-without-comma recall `0.20`. `who … include`: глубина стала 0 через symbolic POP, learned POP transitions `0`. | Контур умеет закрыть данный искусственный/диагностический случай символическим структурным условием. | Это не доказательство, что learned BA44 action/POP сеть выучила вложенные frame closures. |
| SNN spikes/L5 → SpikingLanguageLoop | На валидном policy checkpoint `acba9603…` для `The company who's stated goals` обычный four-tick путь дал 0 spikes и 0 spiking logits. При chemistry actuation off, с production route-lock, experts `[8,4]` оставались активны четыре тика; на tick 2 было 1 024 ненулевых spike elements, L5 norm `1.0`, feature norm `1.0`, spiking logit norm `0.416`. | SNN→language projector является живой выходной связью, но его активация зависит одновременно от временной связности ensemble и химического состояния. | Один контекст и один candidate checkpoint; химия off — диагностическая причинная абляция, а не предлагаемая рабочая настройка. Full chemistry при закреплённом маршруте всё ещё дала 0 spikes. |
| BA44 full-path route dwell | До фикса четыре inner ticks меняли экспертов `[8,4] → [5,9] → [7,8] → [10,6]` при почти одинаковом входе (`cosine 0.95–1.00`) и router margin не выше `0.013`. После фикса production trace удержал `[8,4]` на всех четырёх тиках, пересчитывая gate weights каждый раз. | Обнаружен и исправлен разрыв временного контракта: inference presentation теперь даёт одному выбранному ансамблю полный dwell. Тренировочное routing и fast root tick остаются динамическими. | Измерено на одном checkpoint/query; это не общий benchmark и не подтверждает восстановление end-to-end generation. |
| Chemistry → BA44 spike drive | На том же prefix full chemistry дала `p_release=0.121`, zonal Ado `0.378`, `g_met≈0.189`, 0 spikes. Chemistry actuation off дала `p_release=1.0`, zonal Ado `0`, `g_met≈0.033`; при locked route SNN спайковал. Нейтрализация только release/NMDA или только zonal Ado по отдельности не вернула spikes. | Сбой не сводится к порогу: временная когерентность, пресинаптический release и метаболическое торможение совместно определяют достижение порога. Поэтому порог не снижался. | Нужна калибровка химических effector gains относительно измеренного опорного состояния; до неё нельзя утверждать, что chemistry полезно регулирует BA44. |
| SNN projector state | В ранее измеренном trained checkpoint `last_features.norm=0.0`; `w_projector std=0.00225` против случайного `0.027`; last raster 79 nonzero из 8192, последняя строка нулевая. | Projector был обновлён, но последний/измеренный feature vector был нулевым; ненулевые веса не означают рабочий inference channel. | Замер датирован 12.11 и относится к определённому trained checkpoint; последующий модульный run имеет отличающийся жизненный профиль. |
| BA44 → token selection | Source path использует `syntax_context` для TDR query, full-path guard и post-score candidate modulation; trace пишет применён bias/контекст, candidate budget и position. | BA44 находится внутри активного выборочного пути, а не только в verifier-сценарии. | Эффект модуля отдельно не отделён от `core` readout / TDR / other logits на held-out. |
| Hippocampus → apical language bank (SWR) | Полный NREM report: 2 000 ticks до REM; adenosine gate открыт 156 ticks, ACh gate 1 946, совместно 102 ticks. SWR однократно на 54 ms; 4 language episodes replayed; 152 apical updates / 4 864 rows, 0 skipped; apical feedback включён. Peak process 4.61 GB под limiter cap 6.74 GB. | NREM gate → episode replay writer → `w_swr_dend_out` реально прошёл в одном полном цикле. | Это связь памяти с apical readout, не полное вливание `DualHippocampus.predicted_next` в token logits. Не подтверждает качество ответа. |
| SWR → cortex / hippocampus | В указанном цикле replay обновил апикальную языковую матрицу для 4 отдельных эпизодов. `cortical_write=None`; tagged replay `w_ff` — отдельная очередь/механизм. | Связаны минимум два различных SWS/replay потребителя, их нельзя свести к одному `cortical_bridge_fn`. | Результат относится к одному checkpoint/cycle и не доказывает консолидацию каждого cortical synapse path. |
| REM hippocampal pairs / chimera | Цикл дал `semantic_bridges=992`, `rem_chimera_similarity=0.1087`, `interleaved_pairs=0`. Snapshot имел 20 valid episodes, все `epoch=0`, zero old. | Нулевой interleave в этом цикле вызван cold-start когортою; bridge нельзя оценить этим циклом. `semantic_bridges` — уровень графа, не число созданных links этой ночью. | EC-similarity baseline на real-code selected pairs: 1 000 random banks mean `0.1548 ± 0.0394`, different-concept null `0.1454 ± 0.0370`; exact shuffled selector 2-sided `p=0.1618`. Структурный сигнал не установлен. |
| REM → cortical sprouting | Код соединён: реальные fresh/old episode indices → paired cortical traces → `w_rec.sprout_from_coactivity`, limit 64 per column per pair. 12 focused tests прошли. | Фазовое разделение SWS-prune / REM-sprout и отчётные поля выполняются на тестовых состояниях. | Три inspected v20 checkpoints имели epoch 0: нет реальной fresh+old cohort для измерения созданных связей; validation на полном trained checkpoint не завершена. |
| REM dreamer → graph | REM cycle отчитался `graphs_registered=0`, `pairs_compared=0`; после audit добавлена телеметрия input/eligible graph edges, families/caps. | Сам вызов dreamer не обеспечивает REM graph processing без assertions из world graph. | Причина исходного нуля не была записана; сейчас ведущая code-level причина — недостаточный v20 graph input. Нужен живой отчёт после валидированной ingestion. |
| BA44 connector training → learning | Scope `ba44` обновляет connector transitions из gold observed surfaces; standalone v2 POP metrics указывают слабый безпунктуационный POP recall. | Поверхностные connector weights обучаемы. | Нет отдельной UD supervision для frame/action/state, поэтому успешный connector update не обещает правильный `PUSH/POP`. |
| SWS active MoE → fast/slow synapse | 12 focused tests: 4 новых SWS/REM wiring tests плюс tagged replay conservation, hippocampal fresh/old interleaving и live NREM→REM/SWR checks. В тестах телеметрируются requested/applied transfer L1, moved synapses и removed/created edges. | Контракт фаз и conservation/telemetry проверен на тестовых условиях. | Full pytest, checkpoint sweep и реальная mixed-cohort run не выполнялись. |
| SNN/core snapshots → memory cost | Измерение 16.11: исключение весовых матриц из branch snapshots уменьшило export `696.47 MB → 4.41 MB`; до оптимизации process RAM рос `+4.62 GB` за генерацию, после оставался `4.24–4.34 GB`. | Branch snapshot перестал копировать крупнейшие synapse matrices; живые тензоры не росли. | За это платят межветочным расхождением `u_syn ≈0.2%` на шаге restore. Исторический замер, не повторён в каждом новом кандидате. |
| Full checkpoint load → RAM | fp32 checkpoint 4.3 GB даёт исторически измеренный load peak `~9.6–10.2 GB`; mmap загружался 18.5 s vs 43 s, но Windows restore падал ACCESS_VIOLATION, поэтому mmap путь не используется. | Restore copy — существенная часть потребления памяти; запуск требует лимитера и достаточного свободного RAM. | Это замер 12.11 для конкретной машины/loader; не экстраполировать на другие checkpoints. |

### 9.2 Валидация кода и живого вызова

* `MODULE_MAP_TABLE_2026-11-15.md`: 46 SHIPPED files / 21 713 lines, 4 PHANTOM files / 1 202 lines, 16 DEAD / 4 799 lines; dynamic probe увидел 336 distinct called functions и 94 classes в object graph. Это было профилирование fresh v19 organism в train/chat/generate, а не доказательство эффекта trained checkpoint.
* Короткая live-map проверка в run review 20.11 классифицировала в том кандидате 50 SHIPPED, 1 PHANTOM, 27 DEAD; `flat.py`, physiology, hippocampus, spiking loop и BA44 syntax были вызваны. Это другой профиль и другой revision: count нельзя сравнивать с 15.11 как чистый рост/падение без одинаковой конфигурации.
* 20.11 module review на 116 acceptance cases: `passed=false`, `available=false`, refusal rate `1.0`, содержательных ответов `0`. Independent 4-case raw free-run после сна: EOS `0/4`, exact match `0/4`, mean token F1 `0.0`; обычный assistant fallback сработал `4/4`. Текущая архитектура и wiring поэтому не имеют принятого end-to-end генеративного результата в указанной проверке.
* Измерение спайкового/chemistry run: state serialized `3759 B` против legacy `1056 B` (`3.56×`), chemistry tick `424.4 µs` против `34.0 µs` (`12.5×`), Python heap peak `11.5 KB` против `264 B`; learned policy tensors `48 B`, gain call `73.7 µs`. Heap значения не включают native PyTorch allocator.
* Ограниченная проверка сна: 12 тестов прошли через `tools/limited_run.py`, process peak `2.02 GB`, лог `logs/v20_cortical_sleep_regression_final.log`, RAM cap 5.31 GB. Полный pytest и крупная evaluation matrix не запускались. Пропуск полного набора зафиксирован как пробел, не как pass.
* Генерация, chemistry и SNN probes ограничивались `tools/limited_run.py`; machine budget и профиль Windows описаны в `AGENTS.md`. Диагностические probe/test results не заменяют raw generation на закреплённом trained checkpoint.

## 10. Архитектурные пробелы, подтверждённые текущими данными

1. **Спайковый языковой evidence нестабилен/часто нулевой.** В checkpoint probe все опробованные масштабы молчали, а корковый channel delta был нулевым. Требуется объяснить расхождение с редкими nonzero updates в joint training; пока обучение projector нельзя считать доказательством живого spike-driven readout.
2. **Нужно измерить вклад каждого token evidence path отдельно.** Компоненты можно логировать (`readout`, `spiking`, `pc`, BA44, EOS), но нет полностью воспроизводимого, одинаково trained held-out контроля для каждого пути и их комбинаций. `readout_gain` как общий положительный scaler argmax не меняет сам по себе; доказательство эффекта требует сравнить относительные каналы на одинаковом input/state.
3. **BA44 — не полноценная обученная синтаксическая политика.** Он сейчас строит context, stack/frame state и biases, обучая connector transitions на surface sequences. Есть symbolic closure edge, но frame/valency/PUSH/POP supervision и learned-vs-symbolic attributable test не закрыты.
4. **DualHippocampus теперь имеет direct sparse token-candidate edge.** §13 фиксирует stable DHT ID, извлечённый payload, точный emitted prefix и CA3/query similarity. У старых payload без ID и при пустом sequence prediction нет голоса. Качество на свежей episode cohort ещё не измерялось.
5. **REM cortical sprouting ожидает настоящую межэпохальную когорту.** Текущие изученные snapshots не содержат старых эпизодов. Уровень `interleaved_pairs`/semantic bridges сам по себе не измеряет созданные cortical connections.
6. **REM graph dreamer вызывается без подтверждённого graph feed.** Нужны валидированные asserted/verified graph edges на v20 checkpoint, источник/provenance, caps и telemetry до решения о пользе этой ветви.
7. **Часть внешних Genesis-объектов остаётся dormant или conditional.** Larkum, legacy thalamic speech-action route, valence wave generator, closure verifier и document ranker не следует называть частью горячего token loop без явного вызова и фантом-контроля. BCM reward gate — не заместитель chemistry modulation в core training.
8. **Нет принятого результата обычной end-to-end generation.** Отказ/нулевые метрики на рассмотренных acceptance/free-run случаях важнее декларации wiring complete. Сначала нужно выяснить, является ли вывод отказом grounding gate, пустым candidate set, нулевым SNN/learned content, EOS loss или взаимодействием путей.
9. **Изолированные arms не равны полной причинной атрибуции.** Тренировочные scopes есть, но нужен одинаковый seed/checkpoint/data split, отдельные update norms и held-out behavior по каждому scope плюс joint; chemistry policy сама пока не имеет reward target.
10. **Legacy helper назван как pruning, но не делает live mask pruning.** `execute_sws_synaptic_homeostasis_and_pruning()` не является active MoE sleep contract; в текущем пути маски обрабатывает `column.consolidate()` из `moe_cortex.consolidate_sws()`. В документации и telemetry следует сохранять это различие.

## 11. Приоритетная последовательность дальнейшей проверки

Это порядок снятия архитектурной неопределённости, не план длительного гиперпараметрического sweep:

1. Проверить route-lock на нескольких вложенных префиксах: подтвердить, что фиксируется только ensemble внутри одного awake inference dwell, а веса route продолжают меняться. Сопоставить один root tick с минимум двумя ticks при открытой рамке; набор модулей должен оставаться одинаковым.
2. Калибровать Chemistry по отдельным effectors на одном trained state: `p_release`, `nmda_gain`, zonal Ado → `g_met`/effective threshold. Базовое состояние должно быть явно задано; не компенсировать нулевой сигнал произвольным снижением neuronal threshold.
3. Для того же префикса сопоставить `last_spike_raster`, soma voltage/threshold, `combined_l5_drive`, `SpikingLanguageLoop.last_features`, token projector update norm и `f_mod`. Joint candidate, который показал `75/1579`, отсутствует по записанному пути, поэтому его точную трассу нужно повторить только после восстановления соответствующего артефакта.
4. Изолированно проверить BA44: predicted frame/stack/action до и после `PUSH/POP`, learned connector contribution, symbolic rules contribution; на корпусе без пунктуационных cue. Отдельно supervised frame/action training, если это часть желаемого поведения.
5. На одинаковом trained state выключателями снять contribution BA44, TDR, readout core bank, spiking, PC, apical replay and chemistry. Любой результат сообщать как изменение top-1/top-k/NLL/EOS и feature norms, а не как наличие ненулевого веса.
6. Сохранить полный source/provenance world graph, сделать REM preflight: graph input, accepted edges, registered families, compared pairs. Dreamer оставлять как not-proven пока все input counters не ненулевые.
7. Собрать checkpoint с fresh+old hippocampal episodes и cortical traces после NREM→REM→wake. Только затем проверять межэпохальные hippocampal pairs и newly created recurrent edges с исходной edge mask и per-cycle deltas.
8. После того как короткие causal probes показывают живые output paths, запустить module-isolated training comparison и отдельный joint arm на leakage-checked held-out. Не смешивать исправление wiring с оценкой качества весов.
9. После малых проверок запустить адресный набор интеграционных тестов, затем полный набор через ограничитель ресурсов. Сейчас полный pytest не является выполненной валидацией.

## 12. Реестр источников для воспроизведения

| Файл / артефакт | Что подтверждает |
|---|---|
| `ziwago/organism_core.py` — `ZiwagoOrganism.__init__`, `generate_response`, `_on_sleep_phase`, `_rem_dream`, `sleep_cycle`, checkpoint methods | Внешняя композиция, outer generation/train, sleep transitions, REM graph input, serialization. |
| `ziwago/organism/flat.py` — constructor, `enable_integrated_organism`, `_language_token_components`, `_language_token_distribution`, `_normalize_training_modules`, `train_wave_with_neuromodulator_reward`, `_synthesize_single_beam_from_weights_only`, `pure_neural_generate_response` | Размерности, активный language graph, candidate path, training scopes и free-run loop. |
| `ziwago/organism/integrated.py` — `present`, `present_fast`, `tick`, `_update_limbic`, `_update_hippocampus`, `record_credit`, `modulator_bundle` | Full vs fast tick, sensory relays, chemistry, memory credit, NREM replay. |
| `ziwago/organism/physiology.py` — `advance`, `_integrate`, `f_mod`, `bundle` | Химический clock, phase transitions, energy/sleep gate и signals. |
| `ziwago/cortex/moe_cortex.py` — `step`, `consolidate_sws`, `sprout_rem_links` | Router/MoE, active SWS and REM cortical contracts. |
| `ziwago/cortex/column.py` — `step`, `consolidate` | Колонка, branch/dendrite and synapse inputs; fast-to-slow transfer and pruning. |
| `ziwago/core/synapse.py` — `_effective_weight`, `consolidate_tagged`, `consolidate`, `sprout_from_coactivity` | Эффективный вес, replay capture, SWS transfer/pruning, REM edge creation. |
| `ziwago/cortex/spiking_language.py` — `cortical_features`, `predict`, `learn`, `step` | Spike/L5 feature projection, local CE/apical error connection and update. |
| `ziwago/cognition/language/readout.py`, `parts/readout_math.py`, `predictive_readout.py`, `tdr.py` | Plateau computation, output banks, PC state, token shortlist mechanism. |
| `ziwago/cognition/language/syntax.py` | `BA44AttractorSyntaxBridge` frame context, connector learning and candidate modulation. |
| `ziwago/memory/dual_hippocampus.py`, `hippocampus.py` | Episode store/retrieval, SWR gate, fresh/old REM pairing. |
| `ziwago/organism/verified.py`, `ziwago/cortex/genesis_engine.py`, `ziwago/cortex/next16_core.py`, `ziwago_assistant.py` | Source authority, graph/ontology/assistant side paths, BCM/Larkum/dreamer. |
| `docs/CHEMISTRY_AND_MODULE_TRAINING_2026-11-20.md` | Current chemistry path audit, training scope boundaries, 20.11 SWR/REM/mechanism measurements and caveats. |
| `runs/module_sweep_joint_ba44full_20261120/REVIEW_20261120.md` | Current acceptance/free-run, Chemistry, SNN/BA44, cost and module-map review. |
| `tools/probes/ba44_inner_tick_trace.py` и `runs/ba44_inner_tick_trace_*_20261120.log` | Поколоночные четыре-tick traces и малые Chemistry/router A/B абляции; checkpoint hash записан в каждом JSON trace. |
| `runs/swr_nrem_gate_probe/swr_nrem_full_cycle_20261120.json` | Full NREM/SWR/REM counters and process peak used in §9. |
| `runs/swr_nrem_gate_probe/rem_real_episode_null_20261120.json`, `rem_chimera_baseline_20261120.json`, `rem_real_episode_allpairs_*.json` | Real EC similarity, selector/shuffle nulls, finite-cohort limitations. |
| `logs/v20_cortical_sleep_regression_final.log`, `tests/test_v20_cortical_sleep_plasticity.py` | Focused SWS/REM regression results; not full pytest. |
| `MODULE_MAP_TABLE_2026-11-15.md` | Dated, profiled fresh-runtime file/function/class map. |
| `INNOVATION_PROPOSALS_2026-11-12.md`, `AGENTS.md` §5–§8 | Historical chemistry effect/silence, efficiency, checkpoint RAM and branch-snapshot measurements; treat as dated baselines. |
| `docs/V1_SPEC_HANDOFF.md`, `docs/V2_HANDOFF.md` | Diagnostic v1/v2 isolation, dimensions, experimental metrics and failed/unfinished acceptance. |

---

**Короткий итог карты.** Языковое решение строится в `flat.py`: TDR выбирает конечный пул кандидатов, дендритная матрица, spike/L5, PC, эпизодическая память и BA44 вносят отдельные оцениваемые слагаемые. Для обученного spike projector root inference теперь проходит через full cortical presentation. Stable DHT episode IDs связывают извлечённую память с сохранёнными языковыми продолжениями. Разрежённая память может голосовать только при совпадении извлечённого ID, query similarity и всего выданного префикса. Новая per-token telemetry показывает argmax и вклад каждого канала. На контрольном checkpoint химия оставляет организм awake, но зональный Ado/A1-гейт подавляет SNN до нуля; отключение одного этого входа возвращает почти предельный firing, не исправляя генерацию. Значит, канал подключён, но его диапазон не откалиброван для этого trained checkpoint. EOS выбирается до EOS bias, который в этом прогоне равен нулю. REM dreamer теперь ограничен графами текущего вызова, а не старыми записями в регистраторе. В исследованном 2 500-строчном SQuAD split parser не нашёл ни одной допустимой graph clause. Для graph REM нужны снабжённые evidence annotation факты. Последние результаты, изменения кода и границы проверки зафиксированы в §13.

## 13. Проверка wiring и правки 20.11.2026

Изменения относятся к рабочему коду, не к изолированной v2-spec. N-gram декодер оставлен выключенным.

### 13.1 Вход в корковый SNN и ось времени

* `flat.py` выбирает полный multi-tick inference для checkpoint, у которого `SpikingLanguageLoop.total_updates > 0`. До этого root free-run делал один fast tick даже после обучения той же проекции на полном cortical dwell.
* В одном traced checkpoint `total_updates=1 579` — счётчик вызовов локального learning step, а не числа подтверждённых projector updates: `SpikingLanguageLoop.learn()` увеличивает его даже при нулевом `features` (`spiking_language.py:143`). Progress отчёт этого пилота показывает `spiking_token_updates=0`; значит, 1 579 унаследовано от исходного checkpoint и не описывает сделанное Chemistry-обучение. После предыдущего 5-шагового сравнения расширенная Chemistry нормализована относительно исходного состава агентов: на полном пути эффективный `p_rel=0.346`, `nmda_gain=0.486`, `a1_gain≈0.460`. Это подняло смешанный `p_rel` с ранее измеренных 0.121, но не оживило spike-путь.
* Целевой 3-шаговый A/B на том же checkpoint показал: полный chemistry path заканчивает на EOS при `spike_count=0`; организм awake (`sleep_pressure=0.4106`), а `eos_bias=0` и EOS уже был победителем до применения EOS bias. Нейтрализация release/NMDA меняет выбранные lexical tokens, но spike count остаётся нулём. Обнуление только `zone_ado` поднимает активность до 1 625–1 899 spikes на tick window; Chemistry off даёт 2 045–2 048. Оба варианта выбирают ту же ошибочную последовательность `" to Know Know"`. Это локализует подавление в зональном Ado-пути, а не в sleep phase, EOS bias или одном лишь ExtendedChemistry. Важно: диагностический override `zone_ado=0` одновременно снимает вычисляемый MoE `a1_gain` и нейронные `ado_i` эффекты на GIRK/threshold; этот срез пока не разделяет их вклад. Firing возвращается к насыщенному burst и генерацию не исправляет. Нужна раздельная калибровка A1-пресинаптического и Ado-постсинаптического воздействия, не отключение естественного канала. Это короткий read-only диагностический срез, не acceptance benchmark. Checkpoint SHA-256 `acba9603ec0ed568a7e4856b07913bd527c21069d5e88d47f2125a76edc7f333`.
* Progress snapshot того же обучения (`runs/module_sweep_joint_ba44full_20261120/chemistry_policy_pilot/trained_norm/chemistry_policy/v20_training_progress_1795140604933192400.json`) фиксирует scope `['chemistry_policy']`: 1 завершённую эпоху, 155 принятых BPE-токенов и 123 policy updates (`update_norm=0.04865002`). SNN в этой итерации не обучался: `spiking_token_updates=0`, `spiking_feature_nonzero_tokens=0`, `spiking_neural_spike_tokens=0`, `spiking_l5_nonzero_tokens=0`; `sleep_cycles=0`. Chemistry actuation включена; в конце организм awake, `ado≈0.4186`, последний сохранённый cortical tick `spikes=0`. Раздельные micro-ablations уточнили причинность: отключение только MoE A1-множителя оставляет 0 spikes; обнуление только neuron `ado_i` также оставляет 0; снятие обоих zonal-Ado эффектов возвращает burst. Это синергическое подавление двух ветвей одного сигнала на SNN-пути, который не обучался в этом пилоте; это не диагноз качества обученной спайковой модели. `diagnostics.before` в progress JSON — baseline до обучения (94.4% token error на двух доступных train references, held-out references unavailable), а не post-train acceptance; итоговую полезность этого checkpoint по нему оценить нельзя.
* После этого выполнен один SNN-only epoch от того же исходного checkpoint, с той же Chemistry и теми же 6 train rows (`runs/snn_only_wire_check_20261120`). Результат: 123 local-credit calls, но `spiking_feature_nonzero_tokens=0`, `spiking_neural_spike_tokens=0`, `spiking_l5_nonzero_tokens=0`, `spiking_feature_norm_sum=0`, `spiking_readout_update_norm_sum=0`. Candidate сохранён, но `accepted=false`; исходный checkpoint и master остались неизменными. Это прямое подтверждение, что SNN-путь в текущем Chemistry-контуре не получает обучающего сигнала, хотя `training_modules=['spiking']` и full dwell вызываются.
* Дополнительный Ado response trace (`runs/wiring_ado_scale_curve_20261120.log`) проверил исходный `zone_ado` и 50%/75% его величины: везде 0 spikes; одиночное снятие A1-множителя или neuron `ado_i` тоже оставляет 0. Полное снятие обоих даёт 1 872/1 625 spikes за первые два token windows, Chemistry off — 2 048/2 045. В проверенном диапазоне нет промежуточного operating point: сигнал скачет от нуля к почти полному firing. Это причинно локализует train-signal blocker, но не даёт основания выбирать gain по качеству генерации; нужен независимый контур калибровки двух Ado-ветвей.
* `IntegratedOrganism.present_fast()` обновляет load, calcium и spike totals после cortical output. Обновлённый snapshot измерений поступает в следующую Chemistry step; принудительный hippocampal refresh также передаёт novelty DA в этот же cortical tick. Ранее fast path использовал устаревшие измерения и создавал chemistry bundle до обновления гиппокампом.
* В течение одного awake presentation удерживается top-k ensemble. Gate weights и порядок экспертов обновляются по текущим routing logits. При смене на sleeping phase принудительный маршрут сбрасывается.

Полный multi-ablation и per-token ledger находятся в `runs/wiring_ado_path_split_20261120.log`; четырёхрежимный промежуточный срез — `runs/wiring_channel_ablation_20261120.log`. Расширенные поля ledger включают победителя до/после EOS bias, awake/sleep pressure и поколоночные gates. Предыдущие трассы: `runs/wiring_free_run_final_20261120.log` и `runs/ba44_inner_tick_trace_prod_route_chem_on_20261120.log`. Выводы ограничены одним trained checkpoint и коротким фиксированным запросом. Следующая архитектурная задача — согласовать диапазон двух Ado-ветвей с trained firing path так, чтобы сохранялось разрежённое, а не насыщенное возбуждение; произвольный фикс gain по одной траектории не подтверждён.

### 13.2 Гиппокампальный голос и разрежённый decoder

* В episode payload сохраняется возвращённый `store_composite_episode()` ID. Нельзя считать этот ID индексом `Hippocampus.episodes`: буфер удаляет записи по significance, а DHT хранит отдельную адресацию.
* `DualHippocampus.language_evidence()` использует top-k recall ID, CA3 prediction, cosine query, существующий target sequence и точный уже-сгенерированный prefix. Только первый ещё не выданный токен извлечённого префиксного продолжения может голосовать. Несвязанные/legacy payload не получают выдуманного ID. Точный ответ сохраняется разрежённым candidate evidence, а не плотной памятью размером с весь словарь.
* При token-aligned Theta сохраняется последний успешный DHT recall на ограниченный остаток того же 8-step цикла. Во время подготовки нового prompt этот след очищается.
* `TokenCandidateIndex.propose()` принимает резервный список memory tokens в пределах обычного TDR бюджета. Нулевой вход возвращает только эти valid reserved candidates; он не выбирает случайные ассоциации. EOS по умолчанию не резервируется, а остаётся конкурирующим предсказанием.
* Evidence ledger на каждом decoder step записывает prefix, каналовой winner, candidate count, состояние recall, счёт spikes, калибровочные gains и causal leave-one-channel-out аргмакс для readout/spiking/PC/episodic/BA44/EOS. Запись включена в generation report. Текущие четыре `evidence_log_scales` допускают локальную CE-калибровку и начинаются с единичных gains.

### 13.3 Chemistry policy и ответный результат

`chemistry_policy` продолжает обновляться по supervised next-token CE. Добавлен bounded outcome step на одну обучающую строку длиной до 31 токена за эпоху: production shortlist и фазы остаются активны в read-only организме, семплирование использует сохранённый seed, после выгрузки eval состояния обновляются только policy parameters. Reward вычисляется из нормализованного edit similarity с reference и факта завершения EOS. При превышении бюджета, закрытом physiology gate или неполном supervised примере обновление пропускается с именованным статусом.

Измерение на этом checkpoint и первой подходящей строке SQuAD: 26 шагов, 24 lexical токена и EOS не появился, response reward `-1.0`, eligibility norm `0.022744`, policy update norm `2.2744e-5`. Gold-prefix target не попал в TDR кандидаты ни на одной позиции этой автономной траектории, поэтому её calibration targets и calibration update равны нулю. Это честный отрицательный результат. Он подтверждает подключение награды и локального policy update, но не пользу политики. У supervised teacher-forced calibration отдельный известный сигнал. Бюджет, seed, sequence, reward и нормы находятся в JSON-строке `training_credit` в run log. Полный корпусный reward convergence не измерялся.

### 13.4 REM graph preflight и правила входа

`_rem_dream()` группирует graph edges по semantic family, объединяет повторные копии одной и той же family-edge и фиксирует conditional edge labels. Сопоставление строится только между graph names, отобранными в текущем вызове, поэтому оставшиеся в dreamer старые регистрации не притворяются свежими парами.

Training graph ingestion строит связи только из явных `approved_graph_statements` с проверяемой полной source-sentence цитатой. Evidence обязан находиться в response либо предоставленном source document. Parser должен извлечь из statement и evidence одну и ту же relation, polarity, entity pair и conditions. Обычная языковая строка сама по себе не создаёт graph assertion. У каждой переданной annotation считаются accepted edge либо quarantine. Введена `tools/probes/rem_graph_coverage.py` для отдельного подсчёта извлекаемых unapproved sentence candidates и вручную подтверждённых annotations.

На `chemistry_policy_pilot/train.jsonl` — 6 строк, 1 semantic family, 8 source sentences, 0 parseable approved relations. На `language_v19_v9_subset2500/train.jsonl` — 2 500 строк, 406 families, 3 269 source sentences, 0 parseable relations. Следовательно, немаркированный SQuAD не обеспечивает вход dreamer. Требуются утверждённые relation annotations с прямой цитатой. Код не превращает ответы SQuAD в непроверенные факты и не выдаёт пустой graph REM за работу.

### 13.5 Валидация изменений

Адресный прогон до последних правок: 102 passed, 27 subtests passed, 1.64 GB process peak. В более широком запуске около 180 tests до конца прошли, после чего Windows завершил pytest exception stack overflow при создании полного `ZiwagoOrganism` в `test_v22_content_form_wiring`; сам процесс вышел под ограничителем около 5.86 GB. Три проверенных теста отказали на action commit в тестовом контуре и двух ACh аналитических ожиданиях. Они зависят от общего `IntegratedOrganism/OrganismPhysiology` и требуют отдельного локального разбора. После поздних изменений full suite повторно не запускался. Считать весь тестовый набор зелёным нельзя.

Новые проверки wiring написаны в `tests/test_language_wiring_credit.py`, но этот набор после последних итераций не исполнялся. При пропуске теста это всё ещё открытый дефект по правилам репозитория.

После последних правок `py_compile` всех затронутых Python-модулей и `git diff --check` прошли. Новые pytest не запускались. Ограниченный SNN-only training run завершился с сохранённым, но отклонённым candidate; его отрицательные счётчики обучения и отказ acceptance задокументированы выше.

## 14. P0: оживление каналов и диагностический стенд (21.11.2026)

Этот раздел фиксирует текущий P0-срез. Прогоны выполнены на экспериментальном checkpoint и не доказывают качество обобщения. Значения ниже привязаны к JSON-отчётам в `runs/`.

### 14.1 R1 — возбуждение коры и нормализация признаков

`ziwago/config.py` задаёт целевую долю активности, предел и временную константу адаптации порога, а также частоту и амплитуду фонового пуассоновского входа. `ziwago/core/neuron.py` адаптирует эффективный порог по измеренной активности/квантилю мембранного напряжения; `ziwago/cortex/column.py` подаёт зонально модулируемый химией пуассоновский тонус на базальные дендриты. `ziwago/cortex/spiking_language.py` нормализует spike/L5 блоки перед `w_projector` и сохраняет нормы входных блоков и проекции в телеметрии. `ziwago/organism/flat.py:apply_restore_migrations()` материализует отсутствующие в старых instance-конфигах поля R1 из текущего `USNeuronCfg` и пишет список полей/колонок в `restore_migrations`.

Измерение `runs/p0_fast_homeostasis1ms_20261121.json`: ненулевые спайк- и projector-признаки обнаружены на **38/80 токенов (47,5%)**. Цель R1 — не менее 80%; она **не достигнута**. На 160 активных колонковых шагах средняя доля спайкующих нейронов была около 0,056, медиана — 0; распределение остаётся прерывистым. Средний effective threshold около −66,51 мВ, медиана −69,97 мВ; средний разрыв между порогом и сомой около 6,48 мВ. Следовательно, канал уже не полностью молчит, но стабильное возбуждение fast-пути не подтверждено. Причина расхождения probe и joint-training этим прогоном не установлена.

Контроль после добавления миграции, тот же checkpoint и те же 80 токенов: `runs/p0_fast_post_migration_20261121.json` также дал **38/80 (47,5%)**; ограниченный процесс достиг пика **4,72 ГБ** (`runs/p0_fast_post_migration_20261121.log`). В `restore_migrations` нет `cortical_neuron_config`: у этого checkpoint новые поля уже присутствуют в instance-конфигах, поэтому миграция их не меняла. Следовательно, добавленная миграция защищает более старые конфиги, но не объясняет и не улучшает наблюдаемый результат этого кандидата.

### 14.2 R2 — эпизодический Pool C

`ziwago/cognition/language/tdr.py` объединяет ограниченный бюджетом shortlist пул продолжений, а `ziwago/memory/dual_hippocampus.py` формирует языковое evidence из эпизодических продолжений/CA3. `ziwago/organism/flat.py` подключает приор пула с обучаемым масштабом и novelty/DA-модуляцией; в likelihood-интерфейсе доступны pool-метрики и отключение канала.

В `runs/p0_ablation_insample_fixed_20261121.json` Pool C имел **0 активных шагов и 0 изменений argmax**. NLL при выключении пула совпал с baseline (22,0900), но условие «изменять argmax минимум в 1% токенов» не выполнено. Отчёт относится к одному in-sample примеру; польза Pool C пока не доказана. Подготовленная внешняя SQuAD-проверка непригодна для этого checkpoint: файл содержит 116 случаев, и `runs/p0_ablation_vocabfiltered_20261121.json` исключил **все 116** по причине `reference_contains_oov_token` (у каждого reference есть хотя бы один OOV-токен); это не измерение 116 отказов генерации.

### 14.3 R3 — acceptance harness принятой генерации

`ziwago/evaluation/generation_acceptance.py` классифицирует причины отказов (включая отложенное решение действия, grounding, EOS, нулевые признаки и конфликт путей). `tools/probes/p0_generation_harness.py` запускает free-run, записывает полный JSON и проверяет покрытие классификацией.

В `runs/p0_acceptance_classified_20261121.json` все **20/20** отказов классифицированы, но принятых ответов **0/20**: действие было отложено из-за бюджета решения 16 мс. Временная проба на 32 мс всё ещё отложила действие; на 64 мс оно зафиксировалось за 33 мс. Поэтому `IntegrationConfig` переведён на 64 мс, а восстановление старого значения 16 мс оформлено явной миграцией с записью в `restore_migrations` (`ziwago/organism/flat.py`, `ziwago/organism/integrated.py`).

После этого изменения `runs/p0_acceptance_budget64_20261121.json` дал **0/20 принятых**. Первичный отчёт пометил все случаи как grounding gate и EOS failure, но инспекция показала дефект классификатора: непустой fallback-текст ошибочно считался запуском токенного декодера. Harness теперь считает генерацию начатой только при положительном `response_token_steps` или явном `generation_kind`; при отсутствии токенных шагов записывает `generation_not_started` и, если подтверждено, `grounding_gate`, не приписывая EOS failure. Повторная классификация сохранённых свидетельств: **18 generation_not_started, 2 eos_failure, 20 grounding_gate**. В двух случаях fallback-текст прошёл 32 токенных шага, но EOS не был предсказан; в остальных 18 токенных шагов не было. SLL не выдал принятых ответов; следующие блокеры — grounding/санация утверждений, а для двух запущенных декодирований также завершение через EOS.

### 14.4 R4 — канальная абляция

В `tools/probes/p0_generation_harness.py` добавлен режим `ablation`: одинаковый вход и восстановленное состояние используются для baseline и отключения readout core/SWR/bank, spiking, PC, hippocampus pool, BA44 и chemistry. Отчёт включает top-1/top-k/NLL/EOS, нормы признаков и Pool C; недоступные данные остаются `null`, а не подменяются нулями.

`runs/p0_ablation_insample_fixed_20261121.json` содержит один **in-sample** случай. Baseline: NLL 22,0900, top-1 0,04, top-5 0,12, EOS accuracy 1,0. Выключение readout core и SWR численно не изменило эти показатели; выключение bank дало NLL 22,0917 и top-1 0,08; spiking off — NLL 22,1039; PC off — NLL 22,1299 и top-5 0,08; BA44 off — NLL 22,0875 и top-1 0; chemistry off — NLL 22,0891. Hippocampus-pool off совпал с baseline, что согласуется с нулевой активностью Pool C в этом случае. Один пример не позволяет заключить, что отключённые readout-пути мертвы: это только локальное измерение на checkpoint и префиксе.

### 14.5 Валидация P0

Адресный прогон `tests/test_p0_channel_harness.py`, `tests/test_language_wiring_credit.py`, `tests/test_v19_spiking_language.py`: **47 passed**, **27 subtests passed**, один предупреждающий вывод pytest cache. Это не полный набор проекта. Итоговые регрессии проверяют миграцию P0-параметров старого конфигурационного instance и случай grounding fallback без токенных шагов: он не должен называться EOS failure. Полный acceptance-гейт P0 пока **не пройден**: classification coverage достигает 100%, но критерий хотя бы одного принятого end-to-end ответа из 20 не выполнен, R1 ниже 80%, R2 не меняет argmax.

## 15. P0: локальный гомеостаз и endurance harness (21.11.2026)

### 15.1 Wiring активного микроконтура

Эта схема относится к одному локальному корковому столбцу и его production-контракту owner-clock; она не подменяет измерение всей MoE или организма.

```text
SparselyGatedCorticalMoE / внешний владелец времени
  └─ organism_context: tick, learning_enabled, zone_atp, zone_ado, p_release, ne
      └─ CorticalColumn._mod_ctx: clock_tick, learning_enabled, ACh/NE,
                                  p_rel, a1_gain, lambda_atp, sleep flag
          ├─ w_ff / w_fb / w_rec.drive → базальный/апикальный вход
          ├─ PYR.step → soma + basal + apical compartments, spikes, actual currents
          ├─ PYR → PV → k-WTA perisomatic GABA
          ├─ SST → apical GABA; VIP gates SST
          ├─ USNeuronPool.step → local intrinsic plasticity / theta owner
          └─ external tick → GenesisSynapse.advance_time → optional local learn()

IntegratedOrganism chemistry clock (after sigma readiness, every 32 ticks)
  └─ CriticalityMonitor.observe → HomeostaticController.regulate
      ├─ measured sigma → fast u_syn / met_gain modulation
      ├─ report USNeuronPool.r_ip; controller does not write theta
      └─ every 200 regulator calls (~6,400 owner-clock ticks)
          ├─ GenesisSynapse.homeostatic_scale on w_slow rows
          └─ sampled weight pathology: nonfinite, w_explode, w_collapse
```

`tools/probes/p0_dynamics_harness.py` builds one `CorticalColumn`, then supplies the same monotonic external clock and explicit learning gate used by `SparselyGatedCorticalMoE`. Each probe row records firing, active/silent/burst steps, E/I charge and conductance, local sigma/energy, threshold and weight-row percentiles, finite state, controller updates, scaling reports and pathology status. A direct legacy `column.step()` probe without `clock_tick` was replaced: its 6,500-step run drove `w_ff/w_rec` to zero because it did not exercise the production time-advance path. That result is preserved in `runs/p0_dynamics_scaling_6500_20261121.json` as a harness-path diagnostic and is excluded from the baseline below.

### 15.2 Пластичность, E/I и защита от патологий

* `USNeuronCfg.target_spike_rate` и `HomeostasisCfg.target_spike_rate` теперь имеют общую цель **3%** внутри допустимых **1–5%**. Порог принадлежит `USNeuronPool.step()`; `HomeostaticController` читает EMA `r_ip`, сравнивает цель и не пишет второй раз в `theta`. Локальный PV iSTDP использует ту же цель и ограничивает её диапазоном 1–5%.
* PV-маска строится по индексам top-k, а не сравнением бинарного spike-вектора с нулевым значением k-го пика. Это сохраняет top-k активных позиций и не гасит PV-канал на ties. PV действует на сому; SST остаётся на апикальном компартменте. `USNeuronPool` выдаёт отдельные `last_i_inh_soma` и `last_i_inh_apical`; прежняя телеметрия складывала SST в соматический ток.
* E/I alarm использует **100-мс EMA суммы возбуждающей и тормозной синаптической проводимости**. Мгновенный ток дополнительно логируется отдельно: когда соматический потенциал близок к (E_{Cl}), ток GABA может быть почти нулевым при ненулевом шунтирующем проводимом пути. Для измерителя задан широкий предварительный alarm band **0,01–100**; его калибровка на whole-organism trace ещё не выполнена.
* `PathologyCfg` теперь имеет живого потребителя на шаге столбца: измеряются silence, гиперактивность, sigma, energy collapse, E/I и nonfinite samples. `w_explode=1e3` проверяется на обеих матрицах (`w_slow` и `w_fast`), а `w_collapse=1e-6` — по активным slow-row на медленном cadence scaling. Sigma-пороги 1.2/0.7 в этой реализации пока недостижимы: локальный sigma-estimator сообщает `unreachable_from_current_local_sigma_estimator_range`. Детектор **сообщает**, но сам не обрезает активность и не чинит веса; весовые сигналы дискретны по cadence, не по каждому токену. Eternal-sleep/wake остаются системными, а не локальными детекторами этого столбца.
* Медленный масштаб весов теперь согласован с частотой вызова: `USSynapseCfg.decay=0.999998`, а scaling использует полный feedback rate при сохранённом ограничении шага **±2%**. Восстановление точного legacy default `0.9999` мигрирует в новое значение с отчётом `synaptic_decay_policy`; пользовательские значения decay сохраняются. Состояние локального pathology detector версии 1 обновляется до версии 2 с сохранением счётчиков и отчётом restore migration.

### 15.3 Измерения и их границы

Основной отчёт: `runs/p0_dynamics_homeostasis_v2_6500_20261121.json`; агрегированный baseline обновлён в `runs/p0_baseline_20261121.json`.

| Измерение | Результат | Что подтверждает |
|---|---:|---|
| Проба | 6,500 шагов, 32 нейрона, seed 20261121, rotating sparse, learning on | Один столбец с production owner-clock; не полная MoE |
| Средняя firing rate | 4.336% | Общая доля внутри 1–5%, но первый 1,000-шаговый участок дал 5.73% |
| Оконные firing rates | 5.73%, затем 4.25%, 4.21%, 4.14%, 4.02%, 3.92%, 3.84% | 6 из 7 полных окон в полосе; миллионный gate не выполнен |
| PV/SST-aware E/I conductance ratio по окнам | 32.58, 33.39, 25.68, 18.80, 13.38, 9.38, 7.52 | Тормозная составляющая стала видимой и отношение изменялось; это одна искусственная траектория, не калибровка допустимого диапазона |
| Slow row norm, median FF | 1.320 → 1.272 до due scaling → 1.293 после него | Снижение ограничено, scaling вернул часть нормы |
| Slow row norm, median FB / REC | FB 0.485 → 0.480 → 0.485; REC 0.444 → 0.393 → 0.396 | Раздельная телеметрия путей; REC продолжил снижаться между окнами |
| Один due scaling tick (controller tick 200) | 96 строк; относительная ошибка нормы 6.95% → 5.32%; средний фактор 1.0177, максимум шага 2% | Вызов и измеримый эффект подтверждены на FF/FB/REC |
| Весовые pathology events / invalid samples | 0 / 0; конечное состояние true; максимальная тишина 3 шага | Нет локального сигнала коллапса в этой короткой пробе |
| Скорость | 147.94 шаг/с; расчётно ~1.88 часа на 1e6 | Нельзя считать миллионный критерий пройденным; оценка выше документированного 40-минутного окна процесса |

`runs/p0_dynamics_external_clock_6500_20261121.json` — парный before-фикс результат на том же external-clock сценарии, но с прежним decay. Median FF row norm падал примерно **1.197 → 0.671** до конца прогона; одно ограниченное событие scaling не успевало компенсировать спад. Это основание для согласования decay и cadence. Новый 6,500-шаговый прогон показывает сохранение/частичное восстановление норм, но это всё ещё **один seed, один столбец и один синтетический поток**.

### 15.4 Gate и валидация

Endurance gate в harness требует не менее **1,000,000** шагов, полосу **1–5% в каждом завершённом 1,000-мс окне**, конечное состояние, ноль накопленных pathology episodes/invalid samples и ноль sampled weight-pathology events. Gate оставлен в состоянии **not measured**: 6,500 шагов — диагностический участок, первый участок firing выше 5%, а полный запуск на измеренной скорости оценочно занимает 1.88 часа.

Целевые проверки после изменений: **62 passed, 27 subtests passed** в `tests/test_p0_homeostatic_plasticity.py`, `tests/test_p0_ei_pathology.py`, `tests/test_p0_channel_harness.py`, `tests/behavioral/test_p0_dynamics_contract.py`, `tests/test_v19_spiking_language.py`. `py_compile` и `git diff --check` для затронутых файлов прошли. Полный pytest и миллионный прогон не запускались. Ранее записанная acceptance-граница §14 сохраняется: эти локальные улучшения не закрывают отсутствие принятого end-to-end ответа и не валидируют генерацию организма.

## 16. P0 observability follow-up (21.11.2026)

Это изменение закрывает измерительный wiring для следующего R3/R4 прогона, но не подменяет свежий замер на checkpoint:

* R4 likelihood теперь возвращает предсказанные token ID и для каждого декодерного шага фиксирует L2/RMS нормы логит-вкладов каналов `readout`, `spiking`, `pc`, `episodic`, `syntax`, `eos`. R4 автоматически строит `channel_effects`: paired leave-one-channel-out дельты NLL/top-1/top-k и долю изменившихся argmax для совпадающих case IDs. Таблица является условной абляцией целой модели; эффекты неаддитивны, а межканальные взаимодействия отдельно не идентифицируются.
* В существующем `runs/p0_ablation_insample_fixed_20261121.json` нового поля channel-logit telemetry ещё нет. Зафиксированные там нормы `spike/L5/projector` относятся к одному in-sample примеру; базовые нормы всех логит-каналов будут получены только следующим запуском обновлённого R4 harness на выбранном checkpoint.
* REM dreamer теперь сохраняет для каждого зарегистрированного графа provenance ledger отобранных рёбер: `edge_id`, `source`, `status`, `observed_at`; `_rem_dream()` возвращает ту же ведомость, число источников и рёбер. Старые snapshots загружаются без provenance как пустого словаря; этот факт не превращает legacy-графы в provenance-backed.
* В архивном closed-book отчёте joint-кандидата от 20.11 поле `acceptance.results` содержит все 116 запросов. У всех `clarification=true` и `passed=false`. В 80 строках ответ пустой, в 36 есть текст. У записей отсутствует пошаговая трасса декодера. В отдельном эксперименте на кандидате snn_only все 116 эталонов исключены из R4 по правилу `reference_contains_oov_token`. R3 на 20 случаях этого кандидата дал 0 принятых ответов, 18 `generation_not_started`, 20 `grounding_gate`, 2 `eos_failure`. Эти метки пересекаются. Источники — `runs/module_sweep_joint_ba44full_20261120/joint/v20_acceptance_1795139379429750500.json`, `runs/p0_ablation_vocabfiltered_20261121.json`, `runs/p0_acceptance_budget64_20261121.json`.
* Phase 2 пока не прошла входные гейты: измеренный fast-path spike fraction — **38/80 = 47,5%** (`p0_fast_post_migration_20261121.json`); в единственном совместимом in-sample R4 случае Pool C дал **0 активных шагов / 0 argmax changes**; исследованные snapshots имели только `epoch==0`, поэтому реальный REM fresh/old interleave не измерен. В коде есть `episode_epochs` и fresh/old pairing, но отдельный компонент с именем `R11` не обнаружен. Недельный life-run не запускался.

Адресная проверка добавленного harness/provenance поведения: `tests/test_p0_channel_harness.py`, `tests/test_v22_rem_dream_limits.py`, `tests/test_v19_research_modules.py` — **102 passed**. Запуск использовал локальный pytest basetemp из-за запрета Windows на стандартный `%TEMP%`; остался предупреждающий конфликт существующего pytest cache, без ошибки тестов. Полный генеративный acceptance и новый checkpoint R4 замер пока не запускались.

## 17. Порядок восстановления рабочего контура

Первый результат — обычный `assistant.chat()` отвечает на новую формулировку известного факта. В трассе видны источник факта, токены выбранного луча, выученный EOS и принятие именно этого текста. На контрольном вопросе о неизвестном факте организм запрашивает уточнение. Это проверяет и знания, и право организма ими пользоваться.

### Общая постановка

* Закрепить один доступный checkpoint как точку сравнения, его SHA-256, seed, конфиг, бюджет TDR, режим n-gram off и версию корпуса. Значения из joint и snn_only вести отдельными сериями. Загружать веса один раз на диагностическую сессию. Каждую пару измерений начинать из одного состояния организма, ассистента и генераторов случайных чисел. Повтор baseline → baseline должен воспроизвести маршрут, shortlist и победителей.
* Для быстрой отладки взять три запроса. Первый — положительный контроль из train с проверяемым источником, второй — отложенная формулировка того же известного факта, третий — похожий вопрос о факте, которого в источниках нет. Проверить заранее происхождение факта, токены эталона и EOS в словаре, длину относительно `max_pos`. Подготовить также отдельный зафиксированный набор из 20 запросов для приёмки. Семейства вопросов для приёмки отделить от отладочных, контроль наличия знаний вести по train-источникам. Публиковать покрытие и причины исключений по всему набору. Если пригодных фактов мало, обучить один явно обозначенный диагностический кандидат на компактном корпусе с источниками. Тексты проверочных запросов и эталоны держать вне обучения.
* Одна итерация проверяет одну гипотезу. В одной строке журнала сохранять связь, ожидаемое изменение, исходное состояние, вмешательство, локальный эффект и поведение `chat()`. Существующие `module_map_probe.py`, R3 и R4 дают точки наблюдения. Дорогие проверки запускать последовательно через `tools/limited_run.py`. Для масштаба прежний R4 на одном примере и всех масках занял 176 с, R3 на 20 случаях — 238 с по полям `elapsed_seconds` отчётов §14.

### Очерёдность экспериментов и решений

| Работа | Что сравниваем | Как результат выбирает следующий фикс |
|---|---|---|
| 1. Восстановить маршрут одного ответа | В R3 снять действие, commit, источник/ID и резонанс CA3, imprint, точку раннего выхода, вход в основной beam, шаги выбранного луча, черновик до санитайзера, результат проверки черновика и источник финального текста. Два пути в `flat.py` строят уточнение с одинаковым началом. Счётчик всех шагов также включает работу вне выбранного луча. | Если положительный контроль завершается до beam, проследить запись и извлечение конкретного факта и условие выхода. Если правильный черновик отклонён, проверить его доказательство и привязку к вопросу в grounding. Если ошибается сам черновик, перейти к позиции первой ошибки. Неизвестный факт служит контролем ложного принятия при каждой правке. |
| 2. Найти первый потерянный токен | На одном gold-префиксе сравнить полный выученный словарь с TDR при штатном бюджете. Записать попадание gold, его ранг, ранг EOS и победителя обоих путей. Затем проверить ту же позицию в свободном ходе. В сохранённом совместимом примере shortlist потерял gold на 19 из 25 позиций. | Gold высоко в полном словаре и отсутствует в TDR → исправлять формирование кандидатов. Gold низко уже в полном словаре → проверить вход readout, целевую метку и локальное обновление. При хорошем gold-префиксе и плохом свободном ходе сравнить состояние непосредственно после первой ошибки. |
| 3. Параллельная работа над спайками | Взять одни и те же токены, колонки и начальное состояние. Измерить `present_fast` и полный dwell раздельно, сохранить фактический выбор пути в генерации. Проследить базальную проводимость, зазор сома–порог, растр, L5, вход проектора и логиты. Сравнить настоящий растр с переставленными между входами spike-признаками при фиксированном L5, shortlist и RNG, затем с отключённым спайковым вкладом. | Первая граница с нулевым или неразличимым сигналом определяет правку. Если ненулевые признаки различают входы, но не влияют на ранги, проверить присвоение обучающего сигнала проектору. Гейт R1 — ≥80% токенов fast-пути со спайком. Полезность оценить отдельно по парному NLL и рангу правильного токена на отложенных запросах. |
| 4. Обучить нужную связь и вернуть её в организм | Для локализованного модуля выбрать одну область обучения через `tools/run_language_module_sweep.py --conditions`. Проверить пары вопрос–ответ, число допустимых обновлений, изменение конкретных весов, эффект на новых формулировках. Для Pool C проследить запись эпизода → устойчивый ID → recall → совпадение префикса → голос за токен → место в shortlist. Для BA44 использовать размеченную позицию входа/выхода придаточного и контроль `who / include`. | Пустой recall или потерянный ID требует исправления памяти до обучения приора. Если кандидат уже присутствует, измерить Pool C on/off на одинаковых позициях с учётом изменения состава shortlist. Цель ≥1% изменившихся победителей без ухудшения парного NLL. Показать числитель и знаменатель на совместимых содержательных токенах, EOS учитывать отдельно. Если одна маска меняет также dwell или список кандидатов, записать совместный эффект и повторить при фиксированном посреднике. |
| 5. Проверить сон и накопление когорт | На одном организме обучить порцию A, выполнить SWS→REM, затем обучить порцию B и выполнить второй сон. На каждой ночи сохранить `fresh_episodes`, `old_episodes`, `interleaved_pairs`, SWR-записи, перенос fast→slow, удалённые и созданные связи. Из одного снимка до сна сравнить сон и бодрствование с равным бюджетом тиков на тех же отложенных вопросах о A и B. | Ноль старых после первой ночи направляет к старению/удержанию эпизодов, ноль новых после B — к записи. При смешанной когорте и нуле пар проверять селектор, при парах без корковой записи — перенос cortical traces. Пользу сна определяет удержание знаний A и качество на B относительно контроля. |

### Приёмка и расширение

1. После каждого функционального изменения повторить три коротких запроса и проверить ближайшую downstream-метрику. Когда положительный маршрут заработал, провести независимую проверку на 20 случаях через `chat()`. Для первого принятого нейронного ответа потребовать корректный смысл, источник, реально выбранные токены из весов, EOS и доставку того же текста пользователю. Отдельно вывести правильные уточнения и случаи подстановки графового ответа. После каждого изменения, которое заявляется как улучшение генерации, сохранять отчёт R3.
2. На всём наборе из 116 запросов классифицировать исход и первую наблюдаемую причину с указанием стадии. Для старого архива доступны 116 исходов. Там, где отсутствует трасса, внутреннюю причину маркировать «не измерена». Повтор всей выборки оправдан после проверки классификатора на известных положительных и отрицательных контролях. Открытая генерация, closed-book QA и вопросы с предоставленным документом требуют своих критериев корректности.
3. После короткого положительного результата и двух наблюдаемых циклов сна перейти к семи последовательным циклам обучения, паузы и сна с сохранением состояния. Зафиксировать, какую длительность организма представляет цикл и сколько модельных тиков прошло. Сравнить удержание, новые вопросы и R4 до/после. Отдельный endurance-критерий — 1–5% активных нейронов в каждом полном окне на 10⁶ шагах с конечными весами и без эпизодов коллапса. Доля токенов хотя бы с одним спайком измеряется отдельно.

**Ближайшая итерация** — три контрольных запроса через штатный маршрут, явная точка возврата и одна парная проверка TDR на первой ошибке. По ней выбирается один владелец фикса. Результат итерации можно проверить по конкретному запросу и позиции до перехода к очередному модулю.

## 18. R3 route autopsy и R1 повторный замер (21.11.2026)

### Валидность генеративного кандидата

R3 выполнен на checkpoint `runs/snn_only_wire_check_20261120/checkpoints/ziwago_v20_candidate_1795209429740472100.pt`, SHA-256 `0b537a5e1ca3ca526be1b252d336afb5df228a711c06056efbde3f0b99618a27`. Это диагностический кандидат, не обученная языковая модель: `epochs_completed=1`, `training_modules=["spiking"]`, `spiking_token_updates=123`; при этом `dendritic_pairs_trained`, `response_tokens_trained`, `eos_targets_trained`, `hippocampal_episodes_trained`, `spiking_feature_nonzero_tokens`, `spiking_neural_spike_tokens` и `spiking_readout_update_norm_sum` равны нулю. Источник — `runs/snn_only_wire_check_20261120/v20_training_progress_1795209056639138500.json`.

Счётчик `spiking_token_updates` в коде равен приросту `SpikingLanguageLoop.total_updates`: это число вызовов `learn()`, а не доказательство ненулевого изменения весов. Суммарная норма projector-update — отдельное поле и в этом запуске равна нулю. Локальное изменение корковых синапсов на этих же вызовах в отчёте отдельно не посчитано; его нельзя ни объявлять произошедшим, ни считать исключённым.

На 116 кейсах (`runs/p0_acceptance_116_20261121.json`) принятого ответа нет; измеренное покрытие классификацией — 100%. Индексы этих кейсов сопоставлены с `data/hf/squad/language_v19_v9_squadfull/acceptance.json`: это смешанный набор из **39 TinyStories, 40 Dolly и 37 NPC** кейсов, а не единый закрытый QA-бенчмарк. В отчёте записаны 113 `predecode_epistemic_clarification`; ещё три записи используют особые маршруты: одну constrained-model-surface и две фразы `My name is …`, которые `chat()` трактует как запись имени. Это несовпадение части входного контракта с ожидаемым ответом следует учитывать отдельно от качества нейронного декодера.

Сохранённые выходы были повторно классифицированы офлайн новым route-aware классификатором, без нового вызова модели: `runs/p0_acceptance_116_reclassified_20261121.json`. В этих сохранённых ответах **0/116** вошли в neural beam; исправленная сводка: `generation_not_started=116`, `epistemic_predecode_abstention=113`, `non_neural_response_route=1`, `grounding_gate=116`. Для двух identity-ответов исходный прогон ещё не сохранил route label; их нельзя задним числом считать neural decode или EOS-сбоем.

Route count по типу входа: TinyStories — **39/39** early clarification; Dolly — **39/40** early clarification и 1 constrained non-neural output; NPC — **35/37** early clarification и 2 identity-write ответа без сохранённого route label. Это показывает, что смешанный набор не только out-of-vocabulary для R4, но и содержит разные диалоговые задачи, которые общий QA-критерий не различает.

У всех трёх коротких маршрутных контролей (по одному TinyStories, Dolly, NPC) путь был `predecode_epistemic_clarification`, `main_beam_entered=false`, `main_beam_tokens=0`; CA3 resonance составил соответственно **0.2645, 0.1711, 0.2845**, ниже порога **0.38** в `flat.py`. Следовательно, этот кандидат не проверил способность beam/readout ответить на эти запросы: эпистемический гейт остановил его до декодирования. Источник — `runs/p0_acceptance_route_controls_20261121.json`.

### Исправление измерителя R3

До этой правки суммарные `SpikingLanguageLoop`-тики принимались за доказательство запуска декодера. Но три predecode-отказа набрали токены активности вне beam, а у одной constrained-model-surface-ответной ветки вообще нет learned EOS. Поэтому исторические `eos_failure=4` и часть `generation_not_started` в отчёте полного прогона — ошибки атрибуции стадий, а не четыре доказанные поломки EOS. Теперь `generation_attempted` опирается на явные `main_beam_entered`/нейронный route; R3 сохраняет route, CA3 resonance, семейство источника, число общих SNN-тиков и число токенов beam отдельно. Predecode epistemic и postdecode sanitizer отказы имеют отдельные причины. Новый route-контракт проверен на трёх контрольных маршрутах, но полный набор 116 кейсов после этой коррекции пока не повторялся.

Также найдено, что входной файл acceptance сам по себе непригоден для R4 readout сравнения: `runs/p0_ablation_vocabfiltered_20261121.json` исключил **116/116** эталонов из-за `reference_contains_oov_token`. Прошлый R4 поэтому не дал ни одного парного NLL/argmax сравнения на этих эталонах.

### Повторная проверка спайкового входа

В полном одинаковом 116-кейсовом fast-path замере до изменения homeostasis было **101/464 = 21.77%** токенов со спайком и ненулевыми projector features (`runs/p0_acceptance_116_20261121.log`). После использования напряжения до spike-reset для homeostatic quantile стало **102/464 = 21.98%** (`runs/p0_fast_after_homeostasis_116_20261121.json`). Это практически неизменный совокупный результат: локально устранён измеренный артефакт, но требование **≥80%** не выполнено и широкая активность коры не восстановлена.

В том же отчёте есть **928** активных-column/tick строк: **819 (88.3%)** не дали ни одного спайка, **109** дали спайки. Средняя доля спайков внутри строки по всем строкам — **4.1%**, но среди строк, которые вообще спайковали, среднее **34.8%**. Значит, паттерн здесь — импульсные bursty-колонки, а не ровный малый растр. Silent rows имели средний soma–threshold gap **2.31 мВ** против **−1.26 мВ** у активных; basal input был **1.72** против **2.25**, background events — **4.25** против **5.58**. Это локализует следующий зонд на распространении входа/тайминге и балансе возбуждения, но пока не доказывает одну причину: inhibitory conductance тоже выше в активных строках (**3.86** против **2.01**). Поэтому нельзя объяснять тишину только гипотезой чрезмерного E/I-шунта или повышать общий тонус.

На искусственном all-spike шаге сработали **8/8** нейронов; p97 до сброса был −34.5041 мВ, после 10-мВ сброса — −44.5041 мВ. Новый target совпал с pre-reset p97; прежний код опускал его на 10 мВ. Это точечное исправление корректно по локальному измерению, но не доказательство функционального вклада спайков в ответ.

### Память и локальная проверка

В `Hippocampus.rem_recombine()` исправлено старение одиночного эпизода: ранний возврат раньше не увеличивал `episode_epochs`, поэтому единственный эпизод оставался свежим и не мог встретить более поздний. Теперь его aging отражён в `episodes_aged`, а следующий REM может составить fresh↔old пару. Это подтверждено синтетическим regression-тестом, но реальная межкогортная консолидация на trained checkpoint отдельно не измерена.

Проверки после правок: **52 passed** в `tests/test_p0_channel_harness.py` и `tests/test_v22_memory_honesty.py`; адресная группа R1 ранее прошла **5 passed, 14 deselected**. Синтаксические проверки и `git diff --check` выполнены. Миллионный firing endurance и полное обучение модулей не запускались.

### Следующий шаг обучения

Текущая точка остановки для fine-tuning — не отсутствие тренировочного API, а отсутствие честной совместимой проверки: baseline обучающего отчёта имеет только **2 доступные train-цели**, а среди четырёх сохранённых held-out примеров — **0 доступных readout-целей**. Шесть совместимых строк SQuAD находятся в одном семействе `squad:article:Beyoncé`; тренер запрещает пересечение семей между train и acceptance, требует не менее двух acceptance-кейсов, и полная 116-ка испорчена OOV для readout. Поэтому dendritic-пилот подготовлен как кандидатный маршрут, но не запущен без независимого in-vocabulary acceptance: без него можно было бы подтвердить лишь обновление веса на train, но нельзя измерить удержание или перенос.

Следующая работа — подобрать два или более независимых семейства с полностью совместимыми ответными токенами, затем выполнить один `--conditions dendritic --epochs 1` pilot и проверить `dendritic_pairs_trained`, `response_tokens_trained`, `eos_targets_trained`, изменение readout-весов и парный held-out NLL. До появления такого набора результат остаётся **«decoder untrained/unknown»**, а не отрицательным свидетельством о предельном качестве архитектуры.

## 19. Двухночная консолидация против matched awake-контроля (21.11.2026)

### Условия

Эксперимент выполнен на checkpoint `runs/snn_only_wire_check_20261120/checkpoints/ziwago_v20_candidate_1795209429740472100.pt`, SHA-256 `0b537a5e1ca3ca526be1b252d336afb5df228a711c06056efbde3f0b99618a27`. Оба плеча стартовали с этого состояния, не записывали новый checkpoint; исходный hash после прогонов совпал. Когорты A и B — две синтетические формулировки одного известного SQuAD-train факта о Beyoncé. Это **in-sample механистический зонд**, не тест генерализации.

Сонное плечо: train A → сон 5034 тика → train B → сон 3000 тиков. Первый сон был разбит на вызовы 4096 и 938 тиков; переход в REM к 4096-му тику не считался завершением, цикл продолжался до фактического пробуждения. Awake-контроль прошёл те же 5034 и 3000 тиков и то же обучение A/B. Естественный awake-контроль без изменения режима сам перешёл в NREM на 1171/5034 тиков из-за интероцептивного накопления Process S (`runs/p0_two_night_awake_matched_results_20261121.json`). Поэтому matched-контроль явно обнулял только `intero_sleep_gain` на время awake-интервалов и восстанавливал его после; остальные тики химии, коры и памяти исполнялись штатно. Это контроль «одинаковое время без сна», а не полностью естественная неделя бодрствования.

### Измеренный вклад сна

* Первая ночь: локальный mean zone-Ado был **0.3292–0.3791**; при SWR-пороге **0.35** и ACh-гейте совпадение гейтов было **2849 тиков**. Выполнены **4 языковые записи** и **158 апикальных replay updates**. SWS применил transfer L1 **516.8401**, удалил **1,561,159** существующих рёбер, не создал новых. CA3-норма после цикла — **6.4776**; `w_swr_dend_out` вырос с **0** до **4.0481**.
* После train B в памяти было 22 языка-эпизода: 21 старый и 1 свежий. Вторая ночь завершилась за **3000 тиков**, дала **5 interleaved episode pairs** и состарила обе когорты. SWS transfer L1 — **475.1547**, pruning — **1,205,832** рёбер, sprouting — 0. Однако локальный zone-Ado второй ночи был только **0.3052–0.3295**, ниже порога 0.35: SWR/replay не запускались. Это следующий узкий вопрос для калибровки сигнала между ночами.
* World-graph REM получил **0 входных рёбер**, зарегистрировал **0 графов** и сравнил **0 пар** в обеих ночах. Гиппокампальный replay и REM-рекомбинация работают, но внешний графовый dreamer в этом цикле пуст.
* Сопоставимое awake-плечо не провело aging, SWR, REM или pruning: после двух интервалов все 22 эпизода остались `epoch=0`, `w_swr_dend_out` остался нулевым, CA3-норма изменилась только с **6.1212** после A до **6.1275** после B. В сонном плече CA3-норма дошла до **6.7428** после второй ночи; histogram эпох стал `epoch=1: 1`, `epoch=2: 21`. Это подтверждает эффект сна на память/корковые состояния в заданной конфигурации, но не доказывает полезное языковое обобщение.

### Генерация A/B после двух ночей

Оба конечных запроса были измерены через обычный `assistant.chat()` в read-only evaluation context; каждый стартовал из одного и того же конечного состояния своей ветки. Сонное и awake-плечи дали одинаковый функциональный результат:

| Запрос | После сна | После matched awake |
|---|---|---|
| A — точная формулировка | postdecode sanitizer clarification; `grounded=false`, источников 0, CA3 resonance 0.5044; beam вошёл, но draft был `a.` | тот же маршрут и отказ; `grounded=false`, источников 0, resonance 0.5044; draft пустой |
| B — парафраз | predecode epistemic clarification; `grounded=false`, источников 0, resonance 0.3289; в beam не вошёл | тот же predecode отказ и те же ключевые метрики |

Следовательно, SWS/SWR/REM заметно меняют состояние, но эти изменения **не восстановили полезный ответ** на A/B. На этом контрольном факте полезная генерация остаётся заблокирована grounding/эпистемическим маршрутом и качеством черновика. Отчёты: `runs/p0_two_night_sleep_answer_results_20261121.json`, `runs/p0_two_night_awake_answer_results_20261121.json`; парные отчёты без chat endpoint: `runs/p0_two_night_sleep_recalibrated_results_20261121.json` и `runs/p0_two_night_awake_matched_v2_results_20261121.json`.

### Правки и проверка

SWR использует локальную zonal-Ado шкалу. Исторический порог **0.55** был недостижим в измеренном NREM range этого checkpoint; порог **0.35** дал реальное срабатывание в первой ночи. Вторую ночь он пропустил честно, поскольку Ado не достиг порога. Диагностический runner продолжает сон несколькими ограниченными вызовами до фактического пробуждения, а не принимает REM-вход за завершение. Awake-контроль явно отражает подавление интероцептивного источника Process S и восстанавливает исходный gain. Chat-запросы запускаются каждый в отдельном evaluation context, поэтому не меняют состояние ветки.

Проверки после этих правок: адресная группа физиологии, interoception, SWR-gate и probe — **93 passed**; `py_compile` прошёл; `git diff --check` не нашёл whitespace-ошибок (только уведомления Git о LF→CRLF). Тяжёлые прогоны шли по очереди через `tools/limited_run.py`: сонное плечо с chat — 27.0 мин / пик 5.09 ГБ из 6.31 ГБ; awake — 24.0 мин / 5.05 ГБ из 6.03 ГБ.

## 20. Генерация без внешних abstention/grounding-барьеров (21.11.2026)

### Изменение действующего пути

Предыдущие значения и результаты в §19 остаются историческими снимками до снятия гейтов. После этого изменения обычная генерация проходит до конца neural decoder независимо от низкого CA3-резонанса или отрицательной проверки grounding:

* Убран predecode epistemic gate: низкий резонанс больше не возвращает `I notice you are asking…` и не запускает автоматическое THINK-переформулирование вместо beam.
* Grounding не удаляет multi-clause части, не предпочитает «заземлённые» beams, не заменяет готовый draft уточнением и не блокирует его по `SourceGroundingAuthority`.
* `_finalize()` сохраняет текст и выбранное действие. Grounding возвращается как `generation_verification` с `enforced=false`; он не ставит ответ в quarantine и не запускает дообучение на выходе. Обычный `chat()` сейчас также не записывает prompt/response в `DialogueState`: это исключает загрязнение знаний собственным текстом, но отключает накопление обычной истории диалога.
* Не committed action и `ACTION_ACTIVE_INFERENCE_CLARIFY` из life selector теперь дают диагностическую запись и пропускаются; обычный запрос идёт к `generate_response()`.
* При недоступном counterfactual/analogy модуле или пустых identity/source-history данных assistant не возвращает пустую строку. Counterfactual/analogy продолжают neural route; запрос о прошлом ходе сохраняет прямой BA46-статус памяти, если в эпизодическом журнале нет содержимого.
* Из токенного цикла удалены вызовы `DiscretePredictiveCodingBarrier` (Stranger's Check), остановка по `_language_abstain_requested`, ABAB-маска, bigram/cooldown штрафы и `repetition_barrier`. Повторный кандидат больше не удаляется эвристикой.
* `ContentFormComposer` больше не вызывается из `generate_response()`; API возвращает `enabled=false` вместо попытки post-decoder fallback.

В свободном декодере остаются внутренние компоненты архитектуры: learned token logits и активируемые pathway scores, shortlist TDR, BA44, VTE и SON stop/boundary dynamics. Отдельный open-book/document-QA и acceptance evaluation сохраняют доказательные проверки как требования своих задач; они не переписывают обычный closed-book `chat()`.

### Адресная проверка

* `py_compile` для `flat.py`, `ziwago_assistant.py` и затронутых тестов — пройден.
* Новый P0 harness проверяет low-resonance decoder entry, сохранение ungrounded draft, отсутствие возвратной записи в память, обход непринятого action/clarify решения, fallback при недоступном counterfactual-модуле, сохранение повторного neural winner и отключение ContentFormComposer. Acceptance-классификатор теперь различает `ungrounded_output` и реальную `grounding_gate` до декодирования; bypass незавершённого action больше не отмечается как deferred. Первоначальная группа: **29 passed** (28 P0 + 1 V19 contract); следующий аудит и тесты записаны в §21.
* Более широкая группа до обновления устаревшего теста дала **52 passed / 3 failed**. Один отказ был ожиданием старого sanitizer-поведения; обновлённый контракт отдельно проходит. Два оставшихся не относятся к этим файлам: NREM-тест не увидел вызов `sleep_cycle`, а тест сохранения кандидата получил `WinError 5` при создании временной папки в `Produce`. Полный набор после этих изменений не объявляется зелёным.
* Сделана попытка короткого free-run на `ziwago_v20_candidate_1794861398273957700.pt` (SHA-256 `880acb705fdfaeb437a2f370df445c96c28f8f8576dcbcde4f934bd0bf26dd8b`). `limited_run` ограничил процесс 4.52 ГБ; пик достиг лимита во время `probe_fast_path_activity()` внутри `_prepare_language_query()` (не хватило 4 МБ на CPU tensor). До `assistant.chat()` и beam decoder прогон не дошёл, поэтому live-generation effect не измерен. Hash checkpoint до и после попытки совпал. Следующий замер должен отдельно фиксировать текст draft, `grounded`, маршрут и token-level source trace, но отрицательный grounding уже не должен менять текст/маршрут.

## 21. Аудит влияния верификаторов на обучение, генерацию и память (21.11.2026)

### Остаточный generation gate истории

* В `ZiwagoBiologicalSNNAssistant.chat()` memory-history route ранее отбирал пользовательские записи только со статусом `asserted/verified` и только если `SourceGroundingAuthority.ground()` возвращал true. Это позволяло verifier подавить ответ на запрос «что я говорил?», даже когда запись существовала.
* Gate снят: история пользователя выбирается по provenance (`source` начинается с `user`), включая спорную запись; статус сохраняется в источниках диагностики, а `grounded=false` не меняет выбранный текст и не вызывает neural fallback. Добавлен тест с quarantined user record и verifier, который всегда отвечает false: запись возвращена, verifier не вызван.
* `Document QA` остаётся отдельной extractive задачей с task-scoped проверкой выбранного span (`grounding_enforced=true`); она не участвует в обычном `chat()`.
* THINK helper содержит grammar/grounding checks, но поиск вызовов показал только объявление метода; текущий production путь его не вызывает. Это мёртвый код, а не активная блокировка.
* Строки predecode-отказа `I notice you are asking...` и `I don't have knowledge` в активном production Python-коде не найдены; первая остаётся только в комментариях/исторических отчётах. BA46 history-query имеет допустимый empty-memory status stub («no prior turns recorded»), который не обучает веса.

### Проверенные training gates и пригодность checkpoint

Тренер по-прежнему ограничивает обучающие строки: структурная валидность токенов и длины, `evaluate_grammar_and_artifacts`, `DynamicNeuromodulatoryBCMGate`, затем `SourceGroundingAuthority.ground()` (`run_ziwago_v19.py:409-424`). Но в trainer сначала вызывается `authority.add_record()`, а уже затем `authority.ground()`; следовательно, проверяемая пара уже находится среди записей-оснований. Синтетический probe с пустым world graph дал `grounded=false` до вставки и `grounded=true` после вставки той же пары (`evidence_kind=source_text`). Это показывает, что grounding-gate может подтверждать обучающий пример самим собой; доля строк, для которых это повлияло на результат, не измерена. `rejected_records` объединяет структурные, grammar, BCM и authority причины и не разбивает счётчик по gate. Аналогичный порядок присутствует в `teach_multi_sentence_episode()` для `source != "user"`.

* Joint v20 run 20.11 стартовал без source checkpoint, сделал один epoch; `accepted_bpe_tokens=2111`, `scanned_bpe_tokens=2848`, `rejected_records=10`. Из 50 обученных пар было записано 50 hippocampal episodes и 0 `physiology_blocked_pairs`. В этих условиях примерно 25.9% просканированных BPE-токенов не вошли в accepted training stream; точную долю rejected rows по каждой причине отчёт не даёт.
* Тот же run вызвал 1,579 SNN token updates, но ненулевые spike features были только на 75 позициях (4.75%); L5 был ненулевым на 73. Это checkpoint с частично обученным SNN-каналом, а не доказанный полностью спайковый генератор.
* В bank-модуле запрошено 247,831 update-token entries, выбрано 15,700 (6.33%); 1,155 токенных обновлений явно отклонены memory budget. Это внутреннее ограничение бюджета, а не grounding verifier, но оно существенно ограничивало покрытие.
* Joint-кандидат `ziwago_v20_candidate_1795139097269619400.pt` имеет `accepted=false`; его acceptance от 20.11: **0/116** принятых ответов, refusal rate 1.0. Тот прогон выполнялся до снятия predecode/postdecode gate, поэтому он смешивает качество весов с поведением старого runtime.
* Отдельный SNN-only run 20.11 зарегистрировал 123 update calls при `spiking_feature_nonzero_tokens=0`, `spiking_neural_spike_tokens=0`, `spiking_l5_nonzero_tokens=0` и `spiking_readout_update_norm_sum=0`; его candidate также `accepted=false`. Это не валидное свидетельство обучения SNN-проектора.

Источники: `runs/module_sweep_joint_ba44full_20261120/module_sweep_1795139379791100000.json`, `runs/module_sweep_joint_ba44full_20261120/joint/v20_training_progress_1795134744385873000.json`, `runs/module_sweep_joint_ba44full_20261120/joint/v20_acceptance_1795139379429750500.json`, `runs/snn_only_wire_check_20261120/v20_training_progress_1795209056639138500.json`, `runs/p0_training_authority_self_grounding_20261121.json`.

**Оценка checkpoint:** свидетельств порчи файла нет, но называть эти веса валидированным источником полезной генерации или обученного спайкового ответа нельзя. Они обучались на отфильтрованном потоке; joint acceptance не пройдена, SNN-only обновлялся на нулевых признаках. Это не доказывает, что все веса непригодны; нужен повторный inference на тех же весах с текущим runtime и дешёвые teacher-forced/spike probes после успешной загрузки.

### Тесты текущего состояния

* Кросс-модульная группа P0/SNN/CA3/DualHippocampus/checkpoint restore: **144 passed**, включая 27 subtests. Одно предупреждение — pytest cache `WinError 183`; на assertions не повлияло.
* Matched probe на tiny fresh untrained core: fast path — 1 tick, feature norm 0.7071, spike fraction 1.0; full dwell — 4 ticks, тот же суммарный feature norm, spike fractions `[1.0, 0.0, 0.0, 0.25]`. Перестановка spike-блока в full dwell изменила projector scores (L2 0.11295) и target NLL (1.5842 → 1.6480), но не top-1; в fast path permutation effect был 0. Это тест wiring с рандомной tiny-моделью, не качество checkpoint. Артефакт: `runs/p0_tiny_spike_wiring_20261121.json`.
* Free-run checkpoint не повторён: предыдущая попытка на v20 candidate упёрлась в лимит 4.52 ГБ до `assistant.chat()`/beam. Поэтому после gate removal фактическое изменение текста, spike raster и checkpoint memory retrieval ещё не измерено.

### Зафиксированное изменение памяти

Обычный `chat()` больше не сохраняет ни prompt/response turn в `DialogueState`, ни собственный ответ как обучающую пару. Это защищает веса от самоподтверждения, но normal conversation не накапливается для последующего BA46/history recall. Явное обучение на сообщении пользователя и hippocampal episodes на accepted training pairs остаются отдельными путями. Следующий дизайн-шаг — развести unverified dialogue transcript и verified factual memory, не превращая transcript в цель дообучения.

## 22. Локальные исправления TDR и spike-reset; A1-калибровка открыта (21.11.2026)

### Проверенные изменения

* В `ziwago/organism/flat.py:1746-1748` EOS резервируется среди кандидатов TDR при ненулевом сигнале запроса/префикса/эпизодической памяти. При нулевом запросе без префикса и памяти распределение остаётся пустым — EOS не подставляется как фиктивный ответ. Regression-тест: `tests/test_v21_tdr.py:213`.
* В `ziwago/core/neuron.py:268-275` исправлен reset для случая `theta < E_L`: прежняя формула могла деполяризовать сому после спайка. Новый reset опускает потенциал до порога/покоя; обычная ветвь при `theta >= E_L` сохраняет частичный reset. Regression-тест: `tests/test_p0_channel_harness.py:56`.
* Совместно выполненная адресная группа — `tests/test_p0_channel_harness.py::test_homeostatic_threshold_stays_finite_and_bounded_across_input_switches`, `test_adaptive_threshold_below_rest_does_not_depolarize_on_spike_reset` и `tests/test_v21_tdr.py` — завершилась **14 passed**. `git diff --check` завершился с кодом 0. Pytest сообщил только конфликт создания cache-path `WinError 183`.

Это локальные контрактные проверки. Ни TDR-поправка, ни reset-поправка не были проверены повторным ответом на обученном checkpoint; они не доказывают восстановление спайковой генерации или качества текста.

### TDR остаётся основным измеренным разрывом покрытия

Сохранённый probe `runs/p0_token_rank_results_20261121.json` сравнивает 25 целевых позиций: полный словарь дал средний NLL **5.917**, top-1 **8%**, пропусков цели **0/25**; TDR дал NLL **22.097**, top-1 **4%**, пропустил цель **19/25**. В этом примере EOS присутствовал и был предсказан на последнем teacher-forced шаге, поэтому новый фикс гарантирует scoreability EOS при live TDR, но не устраняет слабый отбор обычных слов. Далее нужны парные позиции при нескольких бюджетах shortlist либо обучаемый предиктор кандидатов с контролем candidate-miss и NLL.

### Почему адаптивная чувствительность A1 пока не включена

Активный cortical path прокидывает `zone_ado` в две точки: MoE задаёт пресинаптический `a1_gain` для FF/recurrent проводимостей (`ziwago/cortex/moe_cortex.py:1433-1439`), а нейрон получает постсинаптический `ado_i`, влияющий на GIRK и порог (`ziwago/core/neuron.py:189,230`). Presynaptic mapping содержит фиксированный масштаб `0.35`; raw Ado остаётся состоянием физиологии.

Предыдущие контролируемые возмущения показали: снятие только одной A1-ветви не возвращало спайки; совместное снятие двух возвращало burst, но не исправляло текст. Это не определяет знак/величину адаптации каждой ветви по одному суммарному firing-rate наблюдению. Поэтому адаптивный receptor controller пока не включён: он мог бы компенсировать Ado постоянно и стереть её сонную модуляцию, а firing-rate одновременно уже участвует в `theta_base` intrinsic homeostasis.

Проектный кандидат для следующего замера — отдельные состояния эффективности pre-A1 и post-A1, сырая `zone_ado` не изменяется; контроллер читает среднюю spike fraction именно активных expert columns (`out.active_expert_ids`, `col._last_s`), обновляет воздействие на следующем тике и замораживается в SWS/REM. Это пока дизайн, не реализованный механизм. Перед реализацией нужна короткая 2×2 проверка чувствительности обеих ветвей на одном и том же состоянии и входе с регистрацией soma–threshold margin, синаптического drive, spike/L5 norms и raw/effective Ado; затем — migration/state-snapshot tests и A/B генерация.

### Полный free-run после трёх направлений

На момент проверки свободно **4.52 ГБ RAM**; измеренный пик загрузки 4.3-ГБ fp32 checkpoint составляет примерно **9.6-10.2 ГБ** (см. §5.3). Поэтому короткий live `chat()` на том же checkpoint после изменений не запускался. Предыдущая ограниченная попытка остановилась в `probe_fast_path_activity()` до `assistant.chat()` и beam decoder. Следующая генерационная оценка должна быть тем же checkpoint и тем же case, но только после появления достаточного свободного RAM, с сохранением route, draft, grounding-decision, EOS и spike telemetry.

## 23. Сравнение стоимости обучения и генерации с Ziwago-main8 (21.11.2026)

### Измеренные точки и ограничения сравнения

| Путь | Измерение | Что оно действительно показывает |
|---|---:|---|
| main8 v16 checkpoint, Windows, `ckpt_generation_check_20261116_235121.json` | 48 токенов за **1.576–1.892 с** | Старый путь мог быстро пройти полный декодер; качество и веса не совпадают с v20. |
| v20 одиночный декодер, запись в `tools/probes/cortical_step_cost.py` | **93.5 с / 64 токена** | Около **1.46 с/токен** у текущей одиночной траектории на измеренном checkpoint. |
| v20 neural beam, та же запись профиля | **266–433 с / вопрос** | Увеличение цены stateful beam; в исходнике probe нет сохранённого raw-JSON с точной длиной каждого ответа. |
| current v20, fresh-организм profile `Produce/efficiency_budget_B_20261112.json` | **13.835 с / 12 max-токенов** | Это свежий, не восстановленный из checkpoint организм; профиль не сравним напрямую с trained main8. Snapshot export/load: **3.161 с / 275 вызовов (22.8%)**; SNN-loop: **3.327 с / 34 вызова**; token components: **3.736 с / 34 вызова**. |
| v20 focused train log `Produce/train_v20_focused_20261116.log` | **36,571.1 с / 300 обработанных записей**, 15,854 accepted BPE tokens; накопленное среднее **121.904 с/запись** | Фактическая скорость узкого локального тренерного прогона, не включает только синтетический profiler. |
| main8 v14 report `Ziwago-main8/Produce/v14_0_pure_synaptic_dialogue_report.json` | **13,949 пар, 666,276 токенов, 61.21 с** | Старый отчётный throughput; путь checkpoint — `/home/jupyter/...`, устройство в отчёте не указано. Это не контролируемый speedup-фактор относительно Windows v20. |

Отдельный `oldver_speed_fresh2_20261116.log` показывает **0.1–0.2 с на запрос**, но ответы там — ранний epistemic-clarification шаблон. Эти строки не запускали содержательную генерацию и не должны использоваться как baseline полезного ответа.

### Почему текущая генерация дороже

1. main8 продолжал каждый onset одной жадной траекторией через `_synthesize_single_beam_from_weights_only`; внешнее сравнение нескольких onset-кандидатов было, но не было ветвления динамического состояния на каждом токене. До оптимизации stateful neural beam с `branch_factor=3` делал полный export/restore на каждой дочерней ветви. С 21.11 общий post-distribution state экспортируется один раз, а дети хранят малый SON/arcuate overlay; первый ребёнок больше не вызывает лишний restore (см. §24).
2. Обученный v20 checkpoint переводит token scoring на full cortical dwell: если syntax frame открыт или `spiking_language_loop.total_updates > 0`, `full_cortical_context=True` (`flat.py:1758-1763`). Integrated-путь делает **4 ticks на token** по `IntegratedOrganismCfg.ticks_per_token` (`ziwago/organism/integrated.py:232`). У main8 генератор опирался на более дешёвое прямое scoring/step ядра.
3. Цена снимков сохраняется даже после того, как крупные синаптические матрицы исключили из beam-state. По текущему профилю один профильный ответ потратил на export/load **22.8%** времени; это стоимость точного ветвления, а не медленного обучения весов.

Эти route/timing описания — срез до P1.2. После P1.2 обученные обновления projector больше не меняют набор вызовов, а `present_fast()` — один полный organism tick; полный путь повторяется по adaptive dwell budget. Новую latency после этого изменения ещё не измеряли, поэтому цифру «4 ticks на token» нельзя переносить на все текущие генерации.

### Почему текущее обучение дороже

* main8 v18 сначала собирал `tok_pairs` эпохи, затем вызывал один `train_wave_with_neuromodulator_reward(tok_pairs, ...)` (`Ziwago-main8/train_ziwago_v18_genesis_dream.py:610`). Старая `train_wave` обновляла простые переходные таблицы в token loop, а dendritic/readout imprint выполняла пакетно через `imprint_response_batch_vectorized` (`Ziwago-main8/train_ziwago_v14_pure_synaptic_dialogue.py:2070-2200`).
* Текущий trainer вызывает training wave с одним `TokenizedDialogPair` на каждую принятую запись (`run_ziwago_v19.py:428`). Само число вызовов API ещё не измерено как заметная доля wall time. Внутри wave каждый response token вызывает `_language_token_components`; при joint-обучении активны full-dwell cortical path, SNN/projector update, PC update и hippocampal credit/recording (`ziwago/organism/flat.py:2289-2340`). При 4 ticks на токен это несколько тысяч полных токенных нейронных циклов даже для небольшой учебной порции.
* Внешний цикл дополнительно считает SDR, проверяет grammar/BCM и source authority, обновляет provenance/world graph, а затем выполняет pre/post language diagnostics и acceptance. Эти проверки важны для честности обучения, но их wall time надо отдельно считать от собственно plasticity wave.

**Вывод:** разницу генерации можно локализовать в коде и профилях: stateful branching, snapshots и четыре биологических тика на токен; snapshot overhead уже сокращён в §24, а его end-to-end эффект пока не измерен. Для обучения код показывает значительно более глубокий per-token multi-module путь, но сохранённые старые и новые timings измерены на разных средах и разных объёмах данных. Данных недостаточно, чтобы приписать замедление batching или получить единый коэффициент; нужен профиль конкретных компонентов обучения на одинаковой машине и записи.

## 24. Снижение стоимости beam-state без изменения кандидатов (21.11.2026)

### Изменение в реализации

После `_language_token_distribution()` все кандидаты одной позиции наследуют один и тот же cortical/memory snapshot. До выбора конкретного токена ветка меняет только состояние SON-наблюдения и `last_arcuate_token_injections`. Поэтому beam теперь сохраняет общий динамический snapshot один раз и хранит на дочернюю ветвь только overlay этих полей; при восстановлении сначала применяется общий снимок, затем branch-local overlay. Первый viable child также начинает с уже текущего post-distribution состояния; полный restore перед ним был избыточен. Публичное состояние выбранного луча после `chat()` также восстанавливается через новый branch-aware loader.

Selective runtime restore теперь может копировать snapshot-тензоры в уже выделенные живые тензоры (`copy_`) с сохранением alias-связей через tensor memo. Этот режим включён только в динамическом state restore для языкового контура, MoE и spiking loop; полное checkpoint-восстановление и прочие callers сохраняют прежний контракт.

### Проверка и измерение

* `tests/test_v20_integration.py::V20IntegrationTests::test_beam_branch_overlay_restores_same_state_as_full_snapshot` сравнивает полный dynamic snapshot после ветвления с состоянием, восстановленным из общего snapshot + overlay.
* Дополнительно прошли round-trip динамического состояния, alias-preservation при in-place restore, тест отсутствия лишнего restore перед первым кандидатом и повторный декодерный regression: **5 passed**. `py_compile` для затронутых модулей прошёл.
* На маленьком тестовом организме (12 замеров после прогрева, CPU) полный snapshot занял **2.384 мс** и содержал **0.592 MiB** tensor payload; branch overlay — **0.093 мс** и **0.005 MiB**. Overlay capture в этом микропрофиле примерно **25.6× быстрее** и несёт примерно **118× меньше** tensor payload на одну дочернюю ветвь. Общий base snapshot хранится один раз на родительскую позицию.

Это микроизмерение механизма снимка, а не end-to-end ускорение генерации на обученном checkpoint. Full restore по-прежнему происходит для ветвей. На дату этого замера dwell оставался четырёхтиковым; adaptive budget добавлен позже в §25. Нужен paired checkpoint benchmark перед заявлением о полном ускорении.

### Границы следующих ускорений

* `train_wave` действительно вызывается по одной записи, но перенос dendritic batch imprint на границы крупных пакетов меняет момент изменения readout-весов и тем самым может менять обучение последующих записей. Это подтверждено микро-A/B на двух одинаково инициализированных tiny organisms, 2 пары, scope=`dendritic`: один batch занял **0.8729 с**, два последовательных вызова — **0.8499 с**; `w_dend_out` различался (`max_abs=0.01146`, `L2=0.06261`), хотя число token updates было одинаковым (16). Этот тест не доказывает поведение полного организма, но показывает, что пакетирование не является доказанным бесплатным ускорением и на маленьком примере не ускорило обучение. Для поведения с тем же порядком обновления пакетный API потребует per-record imprint; основная стоимость остаётся в `_language_token_components()` на каждом целевом токене с полным cortical dwell.
* PC и SNN обучаются отдельными локальными правилами, но оба используют уже рассчитанные `components/cortical_out` одного токенного прохода. Их вызовы нельзя заменить одним обучающим вызовом без переписывания и проверки двух разных update rules; повторного полного cortical forward между ними сейчас нет.
* Адаптивное число beam-ветвей остаётся кандидатом на следующий оптимизационный режим после same-checkpoint comparison. Адаптивный dwell теперь использует предкорковую энтропию shortlist как предварительную оценку ценности следующего коркового прохода; она не заменяет posterior-уверенность после cortical scoring и требует checkpoint A/B.

## 25. Дофаминовая цена внутреннего вычисления (21.11.2026)

### Проводка

При выборе следующего токена `_language_token_components()` считает энтропию распределения кандидатов до спайкового/полного коркового прохода и нормирует её в `[0, 1]`. Этот сигнал передаётся в `IntegratedOrganism.allocate_dwell_budget()`. Для каждого возможного дополнительного cortical tick функция сопоставляет ожидаемую информативность с ATP-ценой; DA меняет ожидаемую ценность, а не напрямую выбирает токен. Используются фактические DA tonic и подписанный DA phasic из последнего живого тика (включая текущие limbic/hippocampal вклады), а не фиксированные значения химии.

Схема политики:

```text
expected_information_gain(k) = normalized_candidate_entropy × value_gain × discount^k
DA_multiplier = clamp(1 + tonic_gain × tonic_deviation + phasic_gain × tanh(DA_phasic / phasic_scale), 0.25, 2.0)
ATP_cost = cost_per_tick × ATP_reference / max(ATP_floor, mean_ATP)
continue iff expected_information_gain(k) × DA_multiplier > ATP_cost
```

Число тиков ограничено `ticks_per_token`; базовый минимум — один. Для открытой BA44-рамки минимум составляет два полных тика, поскольку один fast tick не обеспечивает нужный контекст. `full_dwell` теперь зависит от открытой синтаксической рамки, а не от факта, что SNN когда-либо обучалась. На корневом контексте один `present_fast` остаётся минимальным действием; полный `life.present` выбирается, только если value/DA/ATP-оценка обосновывает дополнительные тики. Обучающий путь сохраняет фиксированный dwell, так что новая политика пока относится к инференсу.

Все параметры явны в `IntegrationConfig`: `dwell_value_gain=0.55`, `dwell_discount=0.55`, `dwell_cost_per_tick=0.20`, `dwell_atp_reference=0.5`, `dwell_atp_floor=0.05`, tonic/phasic DA gains по `0.5`. Единицы expected gain и ATP price — нормированные policy units, не биохимические джоули. Это прозрачная начальная экономика вычисления, не выученная value function; checkpoint-результаты нужны для калибровки.

### Телеметрия и проверка

На каждом токенном шаге `last_token_evidence_trace[*].adaptive_dwell` записывает источник value-сигнала, DA tonic/phasic и множитель, средний ATP, цену тика, маржу каждого решения, выделенный/фактически использованный бюджет и причину остановки. `MoECortexOut.dwell_telemetry` несёт тот же отчёт как эфемерный результат, поэтому он не попадает в динамический снимок состояния и не меняет воспроизводимость beam restore.

Добавлены проверки, что положительный DA увеличивает вычислительный бюджет, низкий ATP сокращает его, нулевая энтропия тратит только минимум, а decoder path согласует фактически прошедшие тики с записью telemetry. В unit-контроле при entropy `0.5` бюджет составил 3 тика для нейтрального DA/ATP, 4 при высоком DA и 1 при ограниченном ATP. Первичная адресная серия этого изменения прошла **32 теста**. Последующая проверка исправлений анализа flat.py записана в §26.

### Граница результата

Механизм теперь причинно задействован в live token generation и измеряет цену/пользу вычисления, но текущая политика задана формулой, а не обучается на исходе мысли/действия. Энтропия shortlist — предварительный proxy ожидаемой информации; она может недооценить случаи, где уверенный, но неверный ранний токен требует дополнительного коркового dwell. Улучшение latency, полезности ответа и EOS после сна на обученном checkpoint ещё не измерено; до такого A/B изменение доказывает wiring и поведение budget-controller, а не качество генерации.

## 26. Исправления по повторному аудиту `flat.py` (21.11.2026)

* `force_hippocampus` больше не теряется в `_cortical_step`: параметр удалён из полного пути, где `life.present()` обновляет гиппокамп на каждом тике; `_prepare_language_sequence(fast=True)` явно передаёт `force_hippocampus=True` только финальному быстрому такту. Убрана устаревшая ветка, которая обнуляла theta при отсутствии `life`; единый `_require_life()` теперь даёт явный отказ вместо небиологического fallback.
* В корневой генерации убран `total_updates > 0` из `full_dwell`. После обучения уверенный корневой кандидат может оставаться на `present_fast`; открытая BA44-рамка или положительная маржа вычисления выбирает полный контур. Это исправляет policy routing; paired checkpoint latency/quality A/B всё ещё нужен.
* OASST2 сохраняет смещение пары внутри текущего JSONL-дерева. Если квота исчерпана посреди дерева, следующий вызов дочитывает его остаток, затем продвигает строковый курсор.
* Кэш апикального retrieval теперь использует точный ключ `(dtype, shape, bytes)`, без `hash()`-коллизии. `evaluation_context` кэширует имена методов и сигнатуры по concrete class; объектное состояние и read-only обёртки по-прежнему создаются отдельно для каждого экземпляра.
* Row-centering pathway-policy weights выполняется при локальном обучении и однократно в checkpoint restore migration, а не на каждом inference-вызове. Миграция записывает удалённый common mode и сохраняет прежние effective gains. Убран лишний `int()` у целочисленного TDR budget, вычисление `syntax_enabled` не повторяется, fallback для отсутствующей химии ловит только ожидаемые ошибки. Исправлен противоречивый комментарий нейромодуляции; удалены неиспользуемые `sys`, `Iterator`, `field` (`datetime` оставлен: он используется при записи provenance).

Проверки: тесты покрывают продолжение OASST2 внутри дерева, точный ключ query, повторное использование patch plan, restore-centering, принудительное обновление гиппокампа в fast path и fast-route обученной корневой генерации. Полная адресная группа: `tests/test_v20_integration.py`, `tests/test_language_wiring_credit.py`, `tests/test_v21_tdr.py` и тест read-only evaluation — **39 passed**; `py_compile` и `git diff --check` прошли. Pytest сообщил только `WinError 183` при создании Windows cache-path, git вывел предупреждения о нормализации LF/CRLF. Полный checkpoint и генерация на весах здесь не запускались.

## 27. Проверка checkpoint и химических динамик (21.11.2026)

### Исправленные контракты

* Все форматы Genesis, включая legacy/v19/v20, теперь выставляют `loaded_genesis_state_from_ckpt` после загрузки Genesis-состояния; структурные restore-пути предварительно сбрасывают флаг. `_save_candidate_legacy` безопасен для свежего core без `loaded_checkpoint_path`. `save_candidate` не мутирует живой путь: сериализатор строит отдельные вложенные mapping-и, а не shallow-view `vars(core)`.
* `_trim_resident_checkpoint_pages()` теперь возвращает измеренное уменьшение working set в байтах через `GetProcessMemoryInfo` до/после `EmptyWorkingSet`; отдельный безопасный вызов без checkpoint сбросил **557,129,728 байт**, пик процесса был **1.46 ГБ** (`runs/review_working_set_probe.log`). Результат пока не включён в отчёт restore.
* `ExtendedChemistry` использует точное экспоненциальное расслабление для `dt_ms`; BDNF сохраняет старое смешивание 0.88/0.12 при базовом шаге 1 ms, но теперь масштабируется по времени. Состояния `AgentLevels` удерживаются в объявленном диапазоне 0..2; цель glutamine неотрицательна. Glycine и AEA явно описаны как фиксированные тональные уровни до появления измеренного источника.
* Опиоидная функция теперь возвращает **добавочную дизингибицию относительно базового состояния**: 0 означает обычный GABA gain, рост значения ослабляет торможение. `IntegratedOrganism._update_extended_chemistry()` передаёт её в контекст колонки; колонка применяет коэффициент `1 - 0.3 × disinhibition` и записывает его в phase telemetry.
* `NeuroChemistry` и `VolumeTransmission` валидируют конечный неотрицательный `dt_ms`, а нулевой шаг является no-op. Непрерывные входы учитывают время; RPE остаётся событийным импульсом. NO/H₂S/eCB интегрируются устойчивым экспоненциальным переходом, а порог усталости аттрактора считает миллисекунды, а не количество вызовов.

### Что было опровергнуто или оставлено открытым

* Ветка SWR не теряет измеренные gate-поля после попытки: `Hippocampus.sleep_cycle()` уже возвращает adenosine, ACh, gate status и причину пропуска. `families_skipped_by_graph_cap` считает семьи за пределами лимита; он не является счётчиком всех невалидных семейств. Mmap `keepalive` остаётся жив в течение `torch.load`, а DataPtr удерживает buffer после выхода из контекста.
* Состояние диалога сериализуется в core runtime и восстанавливается v19/v20. Решение, должна ли загрузка checkpoint очищать разговор для нового чата, является продуктовой политикой; семантика не менялась.
* Время BDNF выбрано для сохранения прежнего per-1-ms коэффициента, а не по отдельной биологической калибровке. `NeuroChemistry` и объёмная передача в production сейчас вызываются с шагом 1 ms; тесты проверяют математическую согласованность при других шагах, но full-checkpoint эффект не измерен.

### Проверка

Добавлены `tests/test_chemistry_review_regressions.py` и `tests/test_organism_core_review_regressions.py`; в `tests/test_volume_chemistry.py` добавлена проверка передачи дизингибиции в E/I gain. Ограниченный запуск этих файлов: **23 passed**, пик процесса **1.56 ГБ** при лимите **1.96 ГБ** (`runs/review_core_chem_tests_retry.log`). Существующая проверка `save_candidate` также выполнена напрямую и прошла; пик **1.79 ГБ** (`runs/review_save_candidate_direct.log`). Её pytest-вызов упирался в недостаточный свободный RAM для traceback/pytest overhead, поэтому тестовый временный каталог перенесён из потенциально read-only `Produce` в writable `runs`. `py_compile` и `git diff --check` прошли. Тяжёлые checkpoint loads, полное тестовое множество и поведенческий inference не запускались.

## 28. Аудит астроцита, SON и архивной иерархии (21.11.2026)

### Подтверждённые исправления

* `AstrocyteMicrodomain.step()` теперь использует экспоненту `exp(-dt/tau_ca)` и получает `dt` из `CorticalColumn.step()`. Удалён лишний множитель `0.997`: при `tau_ca=2500 ms` он создавал дополнительную утечку с эффективной τ около 0.3 с вместо заявленных 2.5 с. Диффузия масштабируется через `1-exp(-diffusion·dt)`; нулевой `dt` не меняет Ca. Границы одномерного домена стали отражающими (нулевой поток), чтобы крайние индексы не взаимодействовали через искусственное кольцо.
* Колонка передаёт рассчитанный глиосигнал через `apply_to_synapses()` в `w_ff`, `w_fb` и `w_rec`; ранее helper был мёртв, а тот же код был продублирован в колонке. `theta_ca_shift()` оставлен скаляром по среднему Ca и теперь явно описан как общий сдвиг порога колонки.
* Для старых snapshots `AstrocyteMicrodomain.migrate_restored_state()` восстанавливает отсутствующий `tau_ca` из сохранённого `decay` (если тот валиден) и материализует отсутствующий `diffusion`. `apply_restore_migrations()` записывает выполненные изменения в `restore_migrations.astrocyte_state`, не меняя веса.
* SON переводит собственные матрицы, мембранные состояния и постоянные векторы на устройство входного токена; короткие/длинные векторы приводятся к контрактной длине, NaN/Inf отклоняются до изменения SON-состояния. CPU-owned fallback `GlobalWorkspace`/`MetaHead` получает явные CPU-копии; обучающая цель readout создаётся на устройстве логитов. VTE проверяет форму кандидатов, конечность числовых полей и непустой список до увеличения счётчика.
* Диагностические скаляры SON собираются одним переносом на CPU вместо нескольких отдельных sync. Сохранено checkpoint-поле `total_dissonance_interventions`, но добавлена точная семантика `total_dissonance_alert_ticks` и telemetry key `son_dissonance_alert_ticks_cumulative`: считаются alert-positive тики, не отдельные действия.
* В архивной `CorticalHierarchy` миелинизация меняет задержки, но больше не переписывает `phase_ring`; `reset_state()` очищает hub и динамическое состояние маршрутизатора, сохраняя выученные задержки. Hub tensors согласуются с устройством `x`, а L5-rate вектор передаётся CPU-маршрутизатору одной пакетной операцией. `max_fanout=0` теперь отключает прямые skip-рёбра; отрицательное значение отклоняется.

### Уточнения по исходному анализу

* Ошибка формы `CorticalColumn.inject_apical_error()` уже была закрыта до этой партии: оба ранних выхода возвращают `torch.zeros_like(self.pyr.v_a)`, а успешный путь возвращает `eff_err`. Замечание было устаревшим; текущие call sites используют shape `[batch, n_neurons]`.
* `self.ast` не является мёртвым: `IntegratedOrganism` вызывает `son.ast.step()`; там же вызываются `son.gw.compete()` и `son.meta_head.step()`. У SON эти GW/MetaHead также являются fallback-веткой при отсутствии внешнего `organism_reflection`.
* Утверждение о сатурации глиосигнала качественно верно, но порог в анализе рассчитан неточно: при `gamma_gli=0.65`, `theta_ca=0.20` и верхнем ограничении gate=1.5 плато начинается примерно при `Ca=0.204`, а не только при `Ca>0.4`. Коэффициент пока не менялся: нет распределения Ca из живого checkpoint, которое показало бы долю времени на плато и обосновало новую шкалу.
* Плотный SON-рекуррентный слой при текущем `n_son=1024` занимает около 4 MiB в FP32. Рост до 8192 дал бы около 256 MiB, но это гипотетическая конфигурация; перевод в sparse без целевой нагрузки и сравнения качества/латентности не обоснован.
* `expand()` в hierarchy создаёт read-only view для `x_fb`; колонка сохраняет его detached и использует для чтения/обучения, подтверждённого места мутации нет. `spikes_all=torch.cat(...)` нужен контракту результата. Округление `f_son` до 4 знаков оставлено: текущий EOS delta-порог 0.14 существенно крупнее шага округления. `opt_temp` clamp оставлен как защитная граница; штатная формула при confidence/dissonance в [0,1] даёт 0.50–1.10. Пунктуационный флаг до SON вычисляется в обоих местах вызова через `is_end_punct`.
* `CorticalHierarchy` и `AxonalDelayPolychronousRouter` остаются экспериментальным архивом с `allow_experimental=True`; исправления не означают его включения в основной v19/v20 маршрут. Устройство hub проверено кодом и CPU-тестами, но полноценный GPU-прогон всей архивной коры не выполнялся.

### Проверка и предел доказательств

Добавлены регрессии для временного шага и нулевого `dt` астроцита, отражающей диффузии, миграции старых параметров, применения гейт-хелпера, `max_fanout=0`, неизменности истории фаз, reset hub/router, валидации VTE и отказа SON на non-finite наблюдении без частичного обновления. На предыдущем срезе адресный набор `tests/test_v22_astrocyte_wiring.py`, `tests/test_v22_dead_modules_decisions.py`, `tests/test_v22_consciousness_thalamus.py` дал **36 passed, 1 skipped** (`logs/sixth_package_focused_tests.log`; пик **1.67 ГБ** при лимите **1.91 ГБ**). После последних небольших правок `py_compile` и `git diff --check` прошли, но повторный pytest не стартовал: `limited_run` получил только **0.90 ГБ** лимита из-за текущего свободного объёма и завершился `MemoryError` до запуска тестов (`logs/sixth_package_focused_tests_final.log`). Opt-in CUDA smoke test также не запускался из-за этого ограничения. Миграция и генерация на прежнем полном checkpoint остались непроверенными; профиль пика около 10 ГБ относится к конкретному fp32-файлу и старому loader, а не является общим требованием к текущим прогонам (см. актуальное правило проекта §5.3).

## 29. Аудит `attention_schema.py`, `meta_head.py`, `workspace.py` (21.11.2026)

### Подтверждённые исправления

* `GlobalWorkspace.compete()` теперь приводит слоты и гейты к устройству первого кандидата, принимает CPU/GPU кандидаты без device mismatch, отклоняет пустые и non-finite векторы **до** изменения состояния. Пустой вызов затухает и для `x`, и для `gate`, сбрасывает ignition/coherence и возвращает нулевой broadcast на устройстве состояния.
* `GlobalWorkspace.energy_hist` ограничен окном 1024 значений; `last_coherence` явно является снимком последнего вызова. Поле `winner_zone` сохранено для совместимости, но документировано как индекс списка кандидатов, а не ID корковой зоны. Энергия остаётся честно помеченной диагностикой без потребителя.
* `MetaHead.step()` переносит резервуар, обученный readout и следы на устройство входного GW; цель local-error создаётся через `out.new_tensor`. CUDA RNG включается в `fork_rng`, чтобы шум ансамбля не сдвигал внешний генератор случайных чисел. Истории ошибки/уверенности обрезаются внутри `step()` до 128 записей, включая прямые вызовы вне IntegratedOrganism.
* Сырая дисперсия ансамбля и использованный эвристический коэффициент 15.0 экспортируются в `MetaOut`/telemetry. Сам коэффициент не перенастраивался: распределения дисперсии на живом checkpoint и калибровочной выборке нет. `w_in`/`w_rec` остаются фиксированной reservoir-проекцией; их фиксированность теперь отражена в контракте.
* `AttentionSchema` при одинаковых логитах выдаёт базовый `alpha_ast` для всех модулей, а не максимальный приоритет всем сразу; молчание маркируется как `baseline`, равные активные триггеры — как `mixed`; `actual_gain` и `exp_acc` ограничиваются вероятностным диапазоном. Семантика legacy-поля `prediction` уточнена через alias `runner_up` и явный telemetry-ключ.
* Selective language snapshots теперь содержат `MetaHead.trace_pre` и не ссылаются на несуществующее `meta_head.elig`. Полный language snapshot содержит также фиксированные `w_in`/`w_rec`; лёгкий beam overlay сохраняет только изменяемые ветвями поля. Ручное обрезание истории в `IntegratedOrganism` удалено: окном владеет `MetaHead`.

### Что в анализе было переоценено или оставлено без изменения

* Утверждение, что `MetaHead` теряет `w_out` при обычном checkpoint restore, неверно: полный runtime snapshot рекурсивно сериализует `son_column`. Отдельного `MetaHead.export_state_dict()` нет, но это не означает потери состояния. Selective language snapshot — отдельный контракт, и в нём перечисленные веса/следы теперь указаны явно.
* `prediction = topk(2).indices[-1]` действительно является runner-up. Для совместимости поле не переименовано; добавлены `runner_up` и прозрачный report. Настоящего прогноза будущего модуля в AST нет.
* PLV не имеет универсального floor 0.5 при произвольных неразвёрнутых фазах: нижняя граница зависит от представления фаз. Формула не менялась, комментарий исправлен. Порог пропуска слота `gate <= 1e-3` и стоимость Hopfield-итераций оставлены: измеренного bottleneck или поведения, обосновывающего новый порог/оптимизацию, нет.
* Масштаб эпистемической дисперсии 15.0 и нормализация `_readout` не перенастраивались. Первый — эвристика, для которой теперь раскрыты сырая величина и gain; второй используется без autograd, поэтому замечание о разрыве производной пока не является действующим дефектом.
* `predicted_loss` проходит через sigmoid и является оценкой ошибки в диапазоне [0,1], а не неограниченным регрессионным логитом; `surprise = |actual_error - predicted_loss|` согласован с этим контрактом. Отдельный `reset_state()` не добавлялся: MetaHead сохраняет контекст между шагами, и вызываемый контракт сброса для новой мысли не установлен.
* AST остаётся скалярным CPU-модулем и не принимает GPU-тензорного входа; GPU-совместимость AST/TRN целиком не подтверждалась. Workspace и MetaHead получили явное выравнивание состояния на устройство входа.
* Обнаружен следующий контрактный риск AST: `actual_focus` добавляется в признаки состояния **до** расчёта logits и одновременно используется как target (`attention_schema.py`; production-вызов передаёт фактически активный expert из `integrated.py`). Это может быть намеренным условием следующего шага по текущему фокусу, но если AST должна независимо предсказывать тот же focus, появляется утечка цели. Не менял без явного определения, предсказывается текущий или следующий модуль; нужна отдельная временная абляция.

### Проверка и предел доказательств

Добавлены регрессии на AST baseline/runner-up/границы вероятности, bounded histories, пустой и невалидный Workspace input, CUDA-устройство/RNG и snapshot/branch restore MetaHead. Через `tools/limited_run.py` с отключённой автозагрузкой сторонних pytest-плагинов адресная CPU-группа из шести регрессий прошла: **6 passed**, пик **1.56 ГБ** при лимите **1.62 ГБ** (`runs/seventh_package_unit_tests_retry.log`). После добавления tie-break проверки `reason="mixed"` соответствующий AST-тест отдельно прошёл: **1 passed**, пик **1.56 ГБ** при лимите **1.67 ГБ** (`runs/seventh_package_ast_tie_test.log`). `py_compile` изменённых модулей и тестов и `git diff --check` прошли. Ранее полный файл с лимитом 1.51 ГБ упёрся в `MemoryError` при формировании traceback; повторный запуск с лимитом 1.11 ГБ завершён лимитером до результата тестов. CUDA smoke test, snapshot subset, полный набор и checkpoint restore не выполнены. Следующий прогон snapshot-тестов требует большего свободного RAM; текущие unit-тесты и статические проверки не заменяют его.

## 30. Аудит корпусов и curriculum: `data.py`, `tokenizer.py`, `corpora.py`, `curriculum.py` (21.11.2026)

### Подтверждённые исправления

* `PairedDialogueStreamer` пропускает повреждённые строки JSONL и не-object записи с подсчётом rejection вместо падения всей волны. Поддержаны `.jsonl`, `.jsonl.gz` и `.json`; неподдержанный формат и отсутствующий файл теперь отражаются предупреждением и счётчиком. Предупреждение повторяется на первом и каждом 100-м отказе.
* Если Cornell conversation-файл есть, а `movie_lines` parquet отсутствует, стример сообщает, что Cornell пары не будут доступны. Пустой/непригодный line index также получает диагностику.
* Cornell теперь сохраняет смещение пары внутри conversation, когда квота заканчивается посреди реплик; следующий вызов продолжает с следующей пары. `reset()` явно начинает Cornell заново. Пары формируются по соседним ходам A→B, B→C и т. д.
* `corpora._encode()` больше не отбрасывает Unicode и возвращает пустой список для пустого текста. Все три BPE потребителя (`corpora`, `flat.encode_text`, worker tokenization) используют явную проверку инициализации вместо `assert`, которая исчезала под `python -O`.
* BPE сообщает `ValueError` с отсутствующим символом и исходным фрагментом при неполном словаре. Ранги merge теперь нумеруются с нуля после служебного заголовка; порядок слияний и ожидаемые GPT-2 ID не меняются.
* `TokenizedDialogPair` и `StimulusResponsePair` проверяют обязательные строки, непустые token-ID списки, целочисленные неотрицательные ID, допустимый split и конечный неотрицательный reward hint. Значения reward больше 1 остаются допустимыми.
* У extra-пар теперь корректная provenance-метка `extra_dialog:<stem>` и стабильный ID файла/строки. Половинная квота вынесена в `extra_pair_budget`. Curriculum документирован как пять конечных bootstrap-этапов; добавлен `FOUNDATIONAL_CURRICULUM_EPOCHS`.

### Что в анализе было переоценено или оставлено без изменения

* Расхождение `2.3/2.4` против default `1.0` не доказывает случайную амплификацию обучения. Текущие production call sites curriculum обходят `.values()` для bootstrap-кристаллизации; веса уроков идут в bootstrap trajectories, а не конструируются как `TokenizedDialogPair`. `quality_reward_hint` в train-wave — усилитель/reward hint, не вероятность; online teaching уже явно использует `2.8`/`3.2`. Clamp до 1 изменил бы контракт. В `data.py` диапазон описан.
* Текущие production callers обходят 5 уроков через `.values()` и не получают `KeyError` на эпохе 6. Сам словарь — конечная bootstrap-таблица, не расписание 10 эпох; произвольный внешний код не должен индексировать её за диапазоном 1–5.
* Детерминированные `pair_uid` указывают на исходную запись и повторяются при повторном чтении того же файла намеренно: это стабильная идентичность обучающего примера, а не уникальный ID каждой волны. Lock для BPE не добавлялся: worker-глобалы должны инициализироваться до кодирования; конкурентная переинициализация задокументирована как неподдерживаемая. Перенос горячего пути под lock не оправдан.
* BPE merge loop остаётся O(L²), кэш — ограниченный, но не LRU. Для текущих англоязычных разговорных фрагментов и URL/кода нет профиля, доказывающего bottleneck; менять алгоритм/политику кэша без замера не стал. `TokenizedDialogPair` не frozen: пары не используются как ключи hash-map, а списки токенов всё равно остаются изменяемыми.
* Третьесторонний `regex` нужен для Unicode-шаблона и теперь указан в docstring токенизатора. В репозитории не найден `requirements.txt`, `pyproject.toml` или setup manifest, куда можно было бы добавить зависимость без введения нового packaging-контракта.

### Проверка и предел доказательств

Добавлен `tests/test_v22_corpus_ingestion_review.py`: malformed JSONL, JSON/JSONL.GZ, unsupported extensions, parquet diagnostic, continuation/reset Cornell, Unicode/empty BPE, worker init, merge ranks, validation данных и граница curriculum. Ограниченный запуск: **11 passed**, пик **0.55 ГБ** при лимите **1.15 ГБ** (`runs/eighth_package_corpus_tests_final.log`). `py_compile` изменённых модулей и тестов прошёл. Pytest вывел только прежний `WinError 183` при создании `.pytest_cache`; для temp-dir использован каталог под `runs/`. Полные tokenizer tests, где импортируется основной `flat.py`, весь набор и checkpoint/обучающий прогон не выполнялись.

## 31. Аудит `basal_ganglia.py` и `config.py` (21.11.2026)

### Подтверждённые исправления

* `BasalGanglia` теперь трактует экземпляр как состояние одного агента и явно принимает только `[N]` / `[1,N]`. Проекция, accumulator, eligibility, action и critic value выравниваются по устройству и dtype контекста. Изменение ширины контекста после первого вызова даёт ошибку вместо тихой потери обученных весов; первая инициализация новой ширины использует seed конструктора.
* После threshold crossing выбранный action сохраняется для `reward()`, а DDM accumulator очищается. `reward()` обновляет только строку выбранного действия даже при `n_actions == context_dim`; Go/NoGo веса ограничены настройками `weight_min`/`weight_max`. Eligibility decay вынесен в `eligibility_tau_ms`; `reset_state()` очищает временное состояние, сохраняя веса.
* `BGOut.action` — device-local `long [1]`; `BGOut.value` теперь скалярное `V(s)`, не вектор весов критика. `decision_ms` показывает накопленное время выбора; конфликт вычисляется один раз за тик. Невалидный batch и reward без предшествующего выбора отвергаются явно.
* Sigma-пороги pathology изменены с 1.2/0.7 на 1.05/0.91: это достижимые значения внутри диапазона локального оценщика [0.905, 1.0632]. Добавлена адресная проверка длительных epilepsy/coma сигналов. В конфиге гиперпрямого пути честно помечено, что `hyperdirect_ms` пока не применяется как задержка в `step()`.

### Что в анализе было переоценено или оставлено без изменения

* Ключевое ограничение wiring: поиск владельцев и production-вызовов не нашёл инстанцирования `ziwago.action.BasalGanglia` в организме. В коде есть отдельные `BasalGangliaActionSelector`, `ContextualActionGate` и моторный `attach_basal_ganglia`, но это другие механизмы. Значит, исправление этого DDM само по себе не меняет текущие ответы/генерацию; до интеграции модуль не считается живым каналом.
* `theta_homeostasis_tau_ms=1.0` не означает полный сброс на каждом миллисекундном тике в текущем `neuron.py`: используется точный коэффициент `1-exp(-dt/tau)`, то есть при `dt=tau=1ms` сдвиг составляет около 63.2%, а не 100%. ALIF-отклонение отдельно затухает через `tau_adapt=300ms`. Конфиг оставлен: тесты фиксируют `1.0`, и изменения без matched spike-path измерения могли бы существенно поменять кору.
* `HomeostasisCfg.target_sigma=0.98` и `IntegrationConfig.criticality_target=0.97` — не конкурирующие значения внутри одного вызова: integrated-путь явно передаёт 0.97, а 0.98 остаётся default при прямом создании homeostatic controller. Корневой `GenesisConfig.n_actions` нигде не читается внутри `ziwago`, поэтому его семантику нельзя безопасно слить с `bg.n_actions` без определения внешнего контракта.
* Абсолютные PV/SST/VIP числа в `ZoneCfg` и `full` preset оставлены: целевая доля тормозных клеток для этих PoC-размеров не задана. `MotorPool` рассчитывает WTA от среднего `g_exc`, поэтому сам множитель `wta_inh` не растёт линейно с размером vocabulary. Разница `alpha_rl` и `USSynapseCfg.eta` относится к разным правилам обновления и не доказывает рассинхрон.
* `hyperdirect_ms` пока только эталонный latency-параметр: задержка STN не моделируется и `decision_ms` сейчас измеряет DDM-накопление. Добавлять задержку без контракта, когда действие считается committed и как долго действует STN hold, было бы выдумыванием динамики.

### Проверка и предел доказательств

Добавлены регрессии `tests/test_ninth_package_basal_ganglia.py` на сброс DDM, latency/value, выбранную строку Go/NoGo для квадратных весов, seed при первой подгонке ширины, отказ от batch/молчащего reset, reset состояния, sigma reachability/firing и CUDA-device alignment (условный тест). В существующем `tests/test_p0_ei_pathology.py` обновлено ожидание достижимости дефолтных порогов. CPU-прогон через `tools/limited_run.py` с CUDA smoke test отключённым: **7 passed, 1 skipped**, пик **1.54 ГБ** при лимите **1.71 ГБ** (`runs/ninth_package_cpu_tests_final.log`). Попытка CUDA smoke test под ограничением 2.01 ГБ упёрлась в инициализацию CUDA (первый запуск — Windows stack overflow/access violation, повторный — CUDA out of memory); device-путь поэтому не подтверждён. `py_compile` изменённых Python-файлов и `git diff --check` прошли. Полный pytest и checkpoint integration не выполнялись.

## 32. Повтор целостной P0-проверки после пакета 9 (21.11.2026)

### Прогон и сравнение

* Повторён адресный интеграционный набор P0/behavioral: `tests/behavioral`, channel harness, matched spike path, homeostatic plasticity, pathology, sleep gate, two-night probe, language wiring credit, cortical sleep plasticity и пакет 9. Итог после коррекции test fixture: **73 passed, 1 skipped**, пик **1.69 ГБ** при лимите **2.83 ГБ**, лог `runs/whole_system_focused_tests_retry_20261121.log`. Единственный skip — CUDA smoke test; под лимитом 2.01 ГБ ранее инициализация CUDA дала access violation/stack overflow, при повторе — CUDA OOM.
* Повторён тот же короткий внешний cortical clock probe: 6 500 шагов, 32 нейрона, seed 20261121, rotating sparse input, target 3%, окно 1 000. Снимок: `runs/p0_dynamics_repeat_6500_20261121.json`; лог `runs/p0_dynamics_repeat_6500_20261121.log`. Состояние конечное, weight-pathology events = 0, 203 controller updates и одно scaling event. Все семь окон попали в 1–5%: 1.29–1.60%; общий firing rate **1.46%**, максимальная тишина **54 шага**, скорость **140.44 шаг/с**. Миллионный критерий не evaluable на таком коротком прогоне.
* Предыдущий совпадающий по длине/seed отчёт (`p0_dynamics_homeostasis_v2_6500_20261121.json`) имел **4.34%** общий firing, но первое окно было **5.73%** и все окна не входили в диапазон; max silent run был 3 шага, pathology alarms не было. Текущий прогон лучше удержал каждый 1-секундный firing window внутри полосы, но сместил средний firing почти к нижней границе и показал **3 окна с `ei_imbalance` alarm**. Это компромисс, а не чистое улучшение.
* В первом текущем окне средний возбуждающий conductance **7.86**, тормозной **0.054** (E/I ≈ **146**); в последнем окне conductance около **2.38/0.059**. `ei_imbalance` alarm наблюдался первые три окна и затем снялся. Статическая трассировка выявила потенциальный wiring-разрыв: `CorticalColumn.step()` обновляет `v_pv`/`pv`, но строит `g_pv` из мгновенного `pv_drive`; другого потребителя `self.pv`/`self.v_pv` в Python-коде нет. Значит, интегрированное состояние PV пока не влияет на соматическое торможение. Это сильный кандидат для следующего matched ablation, но текущие данные ещё не доказывают, что именно он вызвал низкий firing. Изменение sigma thresholds не объясняет эти alarms: их флаг — `ei_imbalance`, не sigma.
* Последний сохранённый whole-organism acceptance до этого повтора остаётся отрицательным: **0/20 принятых**, classification coverage **100%** (`runs/p0_acceptance_budget64_20261121.json`). Последний fast-path checkpoint report — **38/80 токенов со спайками (47.5%)** (`runs/p0_fast_post_migration_20261121.json`), а matched spike-path probe не нашёл gold first token в shortlist и permutation spikes не меняла top-1 (`runs/p0_matched_spike_results_20261121.json`). Эти checkpoint-метрики сейчас не были перепроверены.

### Предел проверки и следующий приоритет

Свежий `chat()`/free-run/acceptance на checkpoint в этом повторе не запускался: на тот момент было около 3.3 ГБ доступной RAM. Это ограничило именно тот checkpoint/run-профиль и не задаёт общего порога для новых архитектурных проверок. По актуальному правилу проекта, старый профиль ≥10 ГБ относится к восстановлению конкретного 4.3-ГБ fp32 checkpoint старым loader; новые checkpoint-free прогоны допускаются под `tools/limited_run.py` с лимитом, рассчитанным по текущей свободной памяти. Зафиксированное ранее acceptance остаётся **0/20** и не было перепроверено в этом повторе; улучшение полезной генерации поэтому не подтверждено.

## 33. Аудит `hippocampus.py` и `dual_hippocampus.py` (21.11.2026)

### Подтверждённые исправления

* `DualHippocampus.tick()` теперь передаёт уже рассчитанные `hout.dg`, `hout.ca3` и `hout.mismatch` в `verify()`. До этого верификатор повторно кодировал DG для DHT-ключа и ещё раз для `predicted_next`; каждое такое обращение повторно увеличивало `dg_usage`. В живом tick DG теперь кодируется один раз, а поиск и prediction используют тот же результат. Для прямого вызова `verify()` без готовых кодов DG/CA3 вычисляется один раз и переиспользуется.
* `Hippocampus.theta_osc()` теперь использует `gamma_slot_ms=25` как временной шаг когнитивного тика. Раньше `step()` и CA3 retrieval фактически считали по 1 мс на тик: при реальном шаге 25 мс это давало **0.28 Гц** (период около 3.57 с), а не заявленные 7 Гц. `theta_gamma_osc()` уже задавал правильные ~7 Гц. Старый метод оставлен совместимым и делегирует исправленную фазу.
* `SBCVSAShardedHippocampus.total_capacity()` теперь сообщает лимит уникальных эпизодов общего реестра: **9 600**, индексируемых в четырёх шардах. Исторические `38 400` были суммой записей шардов, ошибочно названной числом уникальных эпизодов; относительно flat baseline 256 это **37.5×**, а не 150×. Сопутствующие комментарии обновлены.
* `_evict_episode()` уменьшает счётчик конкретного шарда только если строки этого эпизода действительно удалены из его корзин. Повторная/частичная эвикция больше не списывает несуществующую запись со всех шардов.
* `retrieve_multiprobe()` возвращает `speedup_vs_flat_scan=None`, если числитель или число проверенных записей равны нулю, и отдельно сообщает `flat_scan_records`. `top_scores` документированы как salience-weighted scores, а не вероятности.
* Резонанс CA3 батчирует cosine-сравнения по совместимой ширине EC, сохраняя прежнюю семантику обрезки до попарного минимума размерностей и нулевого baseline. Два Python-цикла по следам концептов заменены тензорным обновлением направленных мостов с теми же порогами/коэффициентами. Убрано извлечение скаляра `.item()` в пороге бинаризации и CA3 store.

### Что в аудите уточнено или оставлено

* `silent_period_compute_saving` в текущем коде делит просмотры на `index_size()`, который считает все bucket memberships, включая вторичные LSH-записи. Retrieval перебирает подмножество bucket IDs, поэтому отрицательная экономия не получается при целостном индексе. Кламп не добавлялся: он мог бы скрыть нарушение этого инварианта. Добавлен тест на повторные коды и границу счётчика.
* O(N) поиск дубликата языкового эпизода ограничен 512 записями и выполняется при редком сохранении, а не на каждом токене. Отдельный индекс-set потребовал бы поля/миграции snapshot; до замера стоимости это не оправдывает усложнение restore.
* Кэширование replay errors не вводилось: это сонный путь с буфером до 512 эпизодов, а кэш потребовал бы синхронизации при записи/эвикции и миграции старых snapshots.
* `.item()` в концептуальном графе работал по CPU-owned состоянию. Остальные диагностические скаляры оставлены явными, чтобы не менять устройство или формат результатов; CUDA-путь для этого объекта не подтверждён.
* `compositional_traces` остаётся потенциально неограниченным. Жёсткий лимит изменит сохранение долгих следов; сначала нужно определить и измерить политику вытеснения (recency/salience), затем добавить её с телеметрией.
* `chimera_ca3` сейчас является телеметрией, а REM-пластичность формирует межэпизодный переход из `p_a`/`p_b`. Обучать CA3 непосредственно на бинарной химере — изменение цели обучения, не очевидный баг; это требует отдельной абляции.
* Пустая память даёт resonance=0 и решение `unknown` по контракту арбитра. Reset `MergedLaplaceBank` при изменении batch/device очищает только batch-зависимую рабочую историю. `repair_language_episode_dht_links()` уже строит prefix-индекс по всем DHT-записям; `claimed_ids` намеренно не позволяет связать несколько эпизодов с одним ID. Оценки `top_scores` используются как ранжирование/вес, не как нормированная вероятность.

### Проверка и предел доказательств

Добавлен `tests/test_hippocampus_audit_fixes.py`; обновлены regression tests мощности и DualHippocampus. Ограниченный запуск через `tools/limited_run.py` охватил новые тесты, `tests/test_dual_hippocampus.py`, `tests/test_v22_memory_honesty.py`, `tests/test_integrated_hippocampus.py` и `tests/test_language_wiring_credit.py`: **94 passed** за 7.50 с, пиковая память **1.74 ГБ** при лимите Job Object **1.88 ГБ** (`runs/hippocampus_audit_tests_final_20261121.log`). `py_compile` модулей и изменённых тестов прошёл; `git diff --check` ошибок пробелов не сообщил (только существующие предупреждения о LF/CRLF). Полный pytest, CUDA, checkpoint restore, latency benchmark, обучение и free-run не выполнялись; поведенческая выгода этих исправлений ещё не измерена.

## 34. Аудит `nsm.py`, `phase_vsa.py`, `tcc.py`, `working.py`, `laplace.py` (21.11.2026)

### Подтверждённые исправления

* **NSM — устройство и численная целостность.** Буферы модуля остаются CPU-owned; входные CUDA-контексты и запросы явно переводятся на CPU до VSA-операций. Время эпизода хранится в `float64`, а старые `float32` timestamps при загрузке приводятся к новому dtype. До записи и при restore проверяются конечность значений, размерность, формы буферов, valence/salience и согласованность кольцевого указателя.
* **NSM — конгруэнтность настроения.** Множитель prior ограничен снизу на 0.25, поэтому противоположное настроение не может занулить вклад эпизодической релевантности. Это численная защита, не доказательство калибровки аффективного prior. Живая проводка NSM prior к языковому readout остаётся отдельным pending-подшагом.
* **SilentWorkingMemory.** Нормировка рекуррентного drive раньше отменяла общий масштаб фацилитации: даже почти угасшая ненулевая матрица могла поддерживать полный bump. Активное удержание теперь допускается только при максимальной сумме столбца >1e-3; иначе bump пассивно затухает с τ=20 мс. Для STP и NMDA применён точный экспоненциальный decay вместо явного Euler, который при `dt > tau` мог менять знак весов. Проверяются размер, tau и конечный неотрицательный `dt`.
* **ThetaGammaStoryBinder.** Gamma-индекс теперь считает окна внутри theta-периода: длина цикла `round(gamma_hz/theta_hz)`; `slot_clock` отдельно задаёт слот из theta-фазы. Для 8/40 Гц это пять gamma-окон, а не индекс, ошибочно ограниченный числом синтаксических ролей. Почти нулевой story-frame сбрасывается вместо нормировки шума; низко-/высокоточные входы приводятся к fp32/fp64, а проверка device имеет fast-path. Удалено неиспользуемое поле `_last_x_norm`.
* **LaplaceBank и MergedLaplaceBank.** Проверяются размерность, упорядоченность положительных tau и положительный конечный `dt`; единицы времени для `dt` и tau документированы. При reset коэффициенты `alphas` синхронизируются с устройством и dtype состояния; входы проверяются по форме. `time_cells()` реплицирует крайние шкалы: ось tau упорядочена, но не периодична, поэтому быстрый и медленный края больше не связываются через `torch.roll`.
* **ToroidalRelationAttractor (TCC).** Кодирование и внешний drive перемещаются к устройству живых тензоров. `_recurrent_drive()` стал forwarding-методом и вызывает override `recurrent_drive()` подкласса. Повторная запись существующей метки остаётся совместимой upsert-операцией, но замена другим вектором выдаёт `RuntimeWarning`; `overwrite=False` вызывает `KeyError`. Bump/interference диагностики помечены как stateful. Restore проверяет обязательные поля, конечность/формы матриц, фазовые координаты и соответствие меток anchor-векторов.

### Уточнения аудита и отложенные пункты

* Утверждение, что деление на `facil.sum().clamp(min=1e-6)` само усиливает абсолютный сигнал в 1000 раз, математически неверно: малый знаменатель не увеличивает положительный числитель. Подтверждённая проблема — нормировка отменяет общий масштаб и позволяет слабой остаточной связи поддерживать полный bump; она устранена абсолютным порогом.
* Нижняя граница NSM не делает mood match обученным или калиброванным механизмом. Верхняя граница `alpha` не добавлялась: без измеренного диапазона она произвольно изменила бы конфигурационный контракт. Проверяются конечность и нижняя граница параметра.
* Не введена строгая проверка неизвестных дополнительных полей TCC snapshot: обязательные поля проверяются, незнакомые пока игнорируются. Это сохраняет терпимость к snapshot с расширенной схемой; если будет принят контракт строгой версии формата, проверку extras следует добавить вместе с миграцией.
* Кэши NSM bipolar-векторов/активных индексов, переходной матрицы WLC и максимальной колонки WM отложены: профиля существенной стоимости нет, а кэши требуют инвалидизации при обучении, записи и decay.
* Разделение `clause_pos` и role index в StoryBinder — неоднозначность дизайна, а не подтверждённый дефект; изменение счётчика меняет границы клаузы и требует отдельного набора вложенных клауз.
* Отдельный сериализатор `LaplaceBank` не добавлен: в production используется `MergedLaplaceBank` как рабочее состояние `DualHippocampus`, владельца самостоятельного production restore не найдено. Разные bipolar-конвенции оставлены доменно-специфичными, пока нет подтверждённого пути передачи кодов одного домена в другой.
* Порог фацилитации 1e-3 и пассивная τ=20 мс — явные калибровочные параметры, не выведенные из длительных измерений. Локальные регрессионные проверки есть; длительное удержание WM и оптимальность порога пока не проверены.

### Проверка и предел доказательств

* Добавлен `tests/test_memory_audit2_fixes.py`; ограниченный запуск через `tools/limited_run.py` вместе с `tests/test_v21_nsm.py`, `tests/test_v21_tcc.py`, `tests/test_dual_hippocampus.py` и `tests/test_v22_memory_honesty.py`: **106 passed, 0 skipped** за 3.71 с; пик **1.73 ГБ** при лимите **1.88 ГБ**. Лог: `runs/memory_audit2_tests_retry_20261121.log`.
* Набор проверяет dtype/shape и миграцию старых NSM timestamps, некорректные состояния, затухший bump и большие `dt`, theta/gamma-цикл, края Laplace, alias dispatch TCC, предупреждение о замене отношения и повреждённые snapshots. Это подтверждает локальные контракты; прирост качества генерации, длительное удержание WM, checkpoint restore организма и полезность NSM prior в ответе не измерялись.

## 35. Аудит motor/pool.py по motorreview.txt (25.11.2026)

### Статус wiring

* MotorPool остаётся архивным экспериментом: конструктор требует allow_experimental=True; production-код не создаёт экземпляр. Поиск вызовов на 25.11.2026 нашёл создание только в regression-тестах. Следовательно, исправления ниже улучшают безопасное исследовательское использование, но не меняют живой моторный readout и не доказывают влияние на ответы организма.

### Подтверждённые исправления

* **Device-контракт.** Реализация имеет CPU-веса и многочисленные CPU-матрицы состояния, поэтому reset_state(device="cuda") был некорректным интерфейсом и приводил к несовместимости устройств. Вместо неполной реализации .to() архивный пул теперь явно CPU/fp32-only: запрос другого устройства/dtype отклоняется с понятной ошибкой, CPU-входы приводятся к fp32; контекстные CUDA-тензоры тоже отклоняются до матричных операций.
* **Форма L5 и временные поля.** _align_l5() теперь принимает вектор [n_l5] при batch=1, проверяет ранг и согласованность batch, затем обрезает/дополняет размерность признаков. Переименование self._last_concept исправлено. Счётчики токенного шага переиспользуются через zero_(), а один L5-средний вектор используется для rate и STP в каждом субшаге.
* **Сброс состояния эпизода.** reset_state() очищает prev-token следы, _last_counts, eligibility, pre-trace, firing-rate следы, прежние контексты, BG-решение, exploration drive и реципрокную ошибку; старый v_pre_reset больше не просачивается в следующее обучение. Добавлен reset_statistics() для сброса частотной EMA к равномерной без удаления выученных весов. consolidate() валидирует коэффициент и после переноса веса очищает кратковременные токенные следы.
* **Категориальный сигнал обучения.** Сырые spike counts делились на число тиков, но не на их общую массу; смесь с softmax поэтому не была распределением и давала систематически ненулевую сумму ошибки. Теперь spike-rate нормируется по сумме, при отсутствии спайков используется voltage-softmax; обе target-error смеси имеют сумму ноль. Это исправляет mass bias для WTA-категориального выхода, но не является общим утверждением, что любая биологическая ошибка Urbanczik–Senn обязана иметь нулевую сумму.
* **Неизвестная цель.** При target == 1 апикальные контекстные проекции lap/hip/GW/WM и concept больше не обучаются, как и ранее защищённые role/lateral проекции. Медленный L5-ридеаут сохраняет свой отдельный мягкий unk-сигнал с пониженным масштабом.
* **Spine health.** Матрицы здоровья trigram и role теперь создаются сразу, а не впервые внутри learn(). Консолидация w_lat2_slow и w_role_slow использует guard при ослаблении зрелых связей, симметрично fast/slow защитам L5 и bigram. Положительный floor для подтверждённых переходов оставлен намеренно и снабжён комментарием: запреты self-loop и перехода в <unk> применяются после него.
* **Мёртвый trace.** z_post в этом классе только обновлялся и не читался; удалены его буфер и обновление. z_pre остаётся используемым eligibility-сигналом и сбрасывается на границах эпизода.

### Пункты review, которые отложены или уточнены

* Временные .item()-синхронизации, повторные эффективные матрицы, большинство временных zeros_like/one-hot и повторные outer-продукты не оптимизировались без профиля: класс не входит в production, а кеши/переиспользуемые буферы добавят сложность инвалидации и не докажут прирост живого контура. Переиспользование counts и единичного L5-среднего сделано как локальные безопасные изменения.
* Для указанного в review сценария V=32k память является более крупным ограничением, чем только временные аллокации: w_lat, w_lat2, w_rec_m, w_pop_inh и их slow-копии масштабируются как O(V²). Поэтому заявленные 43 МБ временных тензоров нельзя считать общей оценкой памяти такого пула; соответствующий vocab на машине проекта не проверялся.
* Блочная/разреженная перестройка O(V²) консолидации, изменение знаковой семантики spine-health floor и оптимизация active inference отложены как архитектурные изменения архивного модуля. Нынешний floor касается лишь переходов с накопленным положительным опытом; семантику инверсии/запрета перехода нужно определить отдельным контрактом.
* MotorPool не получил GPU-поддержку: CPU-only соответствует фактической реализации и статусу архива, а не ограничению живого SNN. Отдельного checkpoint restore пути для этого пула не найдено; новых полей в состоянии организма не добавлялось.

### Проверка и предел доказательств

* Добавлен tests/test_motor_pool_review_fixes.py; вместе с tests/test_v22_dead_modules_decisions.py запуск через tools/limited_run.py дал **16 passed** за 7.96 с, пик **1.59 ГБ** при лимите **1.88 ГБ**. Лог: runs/motor_pool_review_tests_20261125.log. py_compile прошёл; git diff --check сообщил только обычное предупреждение LF/CRLF.
* Проверены CPU-only guard, batch/1D L5, очистка следов, нулевая сумма categorical errors, заморозка контекстных проекций для unk, консолидационная spine-защита и reset частотной статистики. Не запускались полный pytest, GPU-путь, benchmark, обучение, генерация или интеграция в организм; полезность этого архивного пула и качество ответов остаются непроверенными.

## 36. Аудит языкового контура `syntax.py`, `tdr.py`, `readout.py` (25.11.2026)

### Проверенная схема проводки

```text
gold/generated prefix IDs
  ├─ BA44 decode + word normalization + UD/irregular/fallback morphology
  │    └─ frame stack + local action policy → syntax candidate biases
  ├─ TDR query bits from prefix → Pool A inverted SDR overlap
  ├─ query vector → Pool B cosine against cached token projections
  ├─ episodic Pool C scores + reserved tokens + optional gold target
  │    └─ deduplicated/rank-weighted union → explicit candidate budget
  └─ selected token columns → ReadoutMath sparse scoring of cortical banks
       └─ candidate logits compete with aligned BA44/spiking evidence
```

* TDR candidate columns are CPU `long` indices by contract; `ReadoutMath.sparse_logits()` and `.readout_components()` move them to the target matrix device before `index_select`. The earlier review’s device-mismatch claim at `_validate_candidate_cols` was false for this live caller path.
* `w_swr_poles` stores distinct cue vectors used to retrieve episodic replay; `w_swr_dend_out` stores output-token columns. Their row/column counts describe different axes, so output-capacity growth must not resize or equate the pole count.
* `max_pos` is the logical response-position limit and does not shrink when an older checkpoint is overlaid. `pos_phase_vecs.shape[0]` is physical capacity and can exceed the logical limit; overlay pads it when shorter. The invariant is physical rows ≥ logical `max_pos`, not equality.

### Подтверждённые изменения

* **BA44 fallback morphology** (`syntax.py::_snn_word_info`): `-ing` now strips doubled consonants only, and includes five-character forms; `-ed` removes a doubled final consonant; `-s` handles four-character forms. Fallback cases cover `seeing→see`, `agreeing→agree`, `doing→do`, `going→go`, `runs→run`, `says→say`, `stopped→stop`, `planned→plan`, and `dropped→drop`. The duplicated `heard` dictionary key was removed, and `agreed→agree` was made explicit.
* **Marker and role observability**: connector initialization emits a `RuntimeWarning` listing relative-clause markers the tokenizer could not encode, since those markers otherwise receive zero context vectors. The local `who/which/that` subject cue is documented as a heuristic; distinguishing subject from object relatives requires dependency-aware context and is not claimed here.
* **BA44 candidate contract**: `modulate_snn_candidates` now rejects `spiking_logits` whose shape differs from the current shortlist logits. Production wiring passes scores for the same selected candidate IDs. The `POP` probability and threshold decision now have separate names, and prefix decoding reuses the decoded last word rather than decoding its token twice. `_decode_prefix_words`’ identical conditional arms were simplified.
* **TDR index growth** (`tdr.py::ensure_vocab`): newly encoded rows are gathered before cache mutation, encoder projection width is checked against the existing index, and the cached projection matrix is migrated to the new batch’s device before concatenation. This avoids device-mismatch errors and avoids partially appending SDR/index entries if encoder dimensions change.
* **TDR budget telemetry** (`tdr.py::propose`): `forced_target` is reported only when the target is present in the returned shortlist; a zero budget can no longer report a selected forced target when the result is empty. `reserved_requested`, `reserved_selected`, and `reserved_dropped` now expose which reserved tokens consume or lose a tight budget. The policy is explicit: reserved tokens consume slots first in caller order.
* **Readout shield ownership** (`readout.py`): `shield` is a live property of `ReadoutRegulators`, no longer a second mutable reference cached in the readout object. Replacing `readout._regulators.shield` is immediately visible through `readout.shield`. `flat.py` checkpoint export now obtains the shield from the nested regulator snapshot rather than assuming a duplicate `shield` key in the readout object dictionary.
* **Episode trace API contracts** (`readout.py`): `upsert_episode_trace` is documented as an unconditional low-level overwrite; collision-safe callers use `register_episode_trace`. `episode_trace()` returning `[]` means missing or ambiguous; `episode_trace_status()` distinguishes these states.

### Уточнения review и отложенные оптимизации

* Review ошибся в примере `previous_content` для `that`: у `the red book that` `prefix_words[-2]` — `book`, то есть существительное непосредственно перед маркером. Реальное ограничение — локальная эвристика не различает субъектное и объектное относительное местоимение; это теперь явно описано.
* Ограничение `examples` в `learn_observed_transitions` не добавлено: production caller в `flat.py` перебирает каждую запись, чтобы посчитать суммы `cos_after` и `lr`; усечение изменило бы отчёт обучения. Если потребуется компактный путь, API сначала должен вернуть те же агрегаты отдельно.
* `score_bridges` имеет пять коннекторов; замена пяти dot-вызовов одной матрицей не получила приоритета без профиля. `math.exp` в четырёхклассовой frame-policy, `pool_b >= vocabulary`, OOV-bit cache и проверка неизменности всего списка ID тоже оставлены без изменений: заявленный эффект не измерен.
* Нормы в `imprint_apical_replay` нельзя считать постоянными между всеми cues: локальное обновление меняет `w_swr_dend_out` после каждой записи. Экспортные `.clone()` сохраняют независимость checkpoint snapshot, а fp16-конверсия/параметризация 64-МБ bank budget не оптимизировались без доказанной горячей стоимости или конфигурационного требования.
* Преобразование `str(ud_lemma)` оставлено как защитное приведение данных загружаемого лексикона. CPU-возврат `_validate_candidate_cols` оставлен как контракт индексов; перенос на device уже происходит до индексирования.

### Проверка и предел доказательств

* Добавлен `tests/test_language_review1_fixes.py`: fallback-лемматизация, предупреждение о потерянных маркерах, форма спайковых логитов, forced target при нулевом/ненулевом бюджете, ширина encoder-кэша, отчёт об урезанных reserved-токенах и живая ссылка на shield.
* Под лимитером `tools/limited_run.py` прошли: новый файл + `tests/test_ba44_syntax_snn.py` + `tests/test_v21_tdr.py` — **22 passed, 10 subtests passed**, пик **1.60 ГБ** при cap **2.05 ГБ** (`runs/language_review1_tests_20261125.log`); `tests/test_v19_apical_feedback.py` + `tests/test_v22_ba44_bridge_learning.py` — **16 passed**, пик **1.57 ГБ** (`runs/language_review1_integration_tests_20261125.log`); checkpoint/shield regressions — **3 passed, 4 subtests passed**, пик **1.63 ГБ** (`runs/language_review1_readout_state_tests_final_20261125.log`).
* `py_compile` прошёл для трёх production-файлов и нового теста. `git diff --check` ошибок пробелов не нашёл; Git сообщил только стандартные предупреждения LF/CRLF. Полный pytest, CUDA, live checkpoint generation, latency benchmark и качество free-run не проверялись. Результаты подтверждают контракты локального кода и синтетический checkpoint roundtrip, но не доказывают улучшение генерации.

## 37. Аудит `pathway_credit.py`, `predictive_readout.py`, `content_form.py` (25.11.2026)

### Проверенная проводка и контракты

```text
final candidate IDs + fused candidate logits
  └─ flat._language_token_distribution(..., credit_observer=...)
       └─ pathway_credit observer: sample one shortlist token, collect aligned
          [readout, spiking, pc, episodic] scores and 4 chemistry features
            ├─ eligibility update → chemistry_path_policy_weights [4 features, 3 paths]
            └─ evidence calibration → evidence_log_scales [4 evidence paths]

previous/current token IDs + topic vector + L5 vector
  └─ PredictiveCodingCorticalReadout state z = normalize([topic, L5, current,
       0.65*previous + 0.35*previous-2])
       ├─ batch local CE training (temperature ×10)
       └─ candidate score = raw cosine; production candidate fusion scales PC
          evidence by ×2.2 and adds aligned auxiliary logits

grounded RoleFiller records
  └─ ContentFormComposer → theta/gamma multiplexer encode/decode
       └─ role vocabulary cosine recovery → availability + closure gates
            └─ rendered composition with per-role provenance
```

* The live language decoder calls `credit_observer` once per non-empty final candidate distribution, after score fusion. The observer now enforces one call per decoder step and shape alignment among IDs, logits, and all four pathway score vectors. This is local credit on a fixed shortlist; it does not backpropagate through retrieval, TDR, BA44 or the spiking core.
* Chemistry feature order is explicitly `[ach, ne, da, ht]`; learned controlled paths are `[readout, spiking, pc]`. `features[4] @ weights[4,3]` produces three path gains. Episodic evidence is intentionally excluded from that policy matrix and has its own fourth evidence calibration scale. Eligibility is the outer product `[features, controlled paths]`, so the reviewed axis-mismatch claim does not match the actual tensor semantics.
* `response_reward` expands to `1.5*similarity - 1 + 0.5*similarity*ended`. EOS contributes in proportion to content similarity; it does not add a fixed reward when content similarity is zero. The implementation and docstring now state this decomposition.
* The chemistry gain clamp (`0.35`) and evidence calibration clamp (`0.7`) are named once in `pathway_credit.py` and imported by the production core, so learning and actuation use the same gates. Row-centering keeps the policy relative across pathways; it cannot create a common global logit multiplier.
* `PredictiveCodingCorticalReadout` checks device, batch, and feature shapes and converts IDs/vectors to the model device/dtype. IDF reads the pre-update frequency in both batch and counterfactual training, so the first observed target is not prematurely treated as frequency 2. `total_pc_updates` counts supervised target positions (a batch contributes its row count), not function calls.
* `score_candidates()` returns raw cosine evidence, not calibrated probabilities. Batch local CE uses ×10 for its training objective; counterfactual local CE uses the production candidate scale ×2.2 plus auxiliary evidence. These are intentionally distinct objectives, so the review's raw-scale difference is not by itself a proof of an inference bug. The reverse projection used for local token-embedding updates remains an approximation, not the exact derivative through normalization.
* Role dictionary construction accepts tensor embeddings or real-valued embedding sequences and rejects integer token-ID sequences. Recovery ignores blank labels, zero/non-finite/wrong-width entries and vectorizes cosine scoring; invalid decoded vectors produce explicit refusals. Missing role availability/decode entries also return a named refusal rather than raising an opaque `KeyError` or silently composing.
* `allow_dynamic_roles` is now stateful and round-trips through composer and organism genesis snapshots. Canonical roles retain their named slots; enabled unknown roles use available physical slots, with an explicit refusal when requested roles exceed capacity. A caller-supplied multiplexer remains the authoritative owner of its slot/bin configuration and preserves shared object identity during restore.

### Что в review было неверно, и что отложено

* Утверждение, что EOS даёт постоянный бонус при нулевом сходстве, неверно при фактической формуле. Приведённый в анализе контрпример ошибочно заменил плавный множитель на фиксированный бонус.
* Утверждение о смешении осей eligibility также неверно: путь и признак разделены outer product-ом, а четвёртый episodic-путь явно обслуживается отдельной калибровкой. Теперь порядок осей и ограничения закреплены проверками.
* Различие ×10/×2.2/×1 нельзя исправлять механическим выравниванием: это масштабы разных обучающих/скоринговых контрактов. Для утверждения о калибровочном дефекте нужны matched logits/NLL на одинаковых кандидатах и цели; такой поведенческий эксперимент не проводился.
* `telemetry()` остаётся cold-path снимком и включает экспорт состояния мультиплексора; его объём/частота вызова не профилировались. `theta_windows` хранится в последнем отчёте композиции; удержание памяти на длительном потоке не измерялось. Это не подтверждённые утечки.
* Изменения не доказывают улучшение полезной генерации: полный pytest, checkpoint free-run, live `chat()`, GPU путь и NLL/acceptance сравнение не запускались. Они закрывают локальные контракты и крайние случаи, а не качество всей языковой системы.

### Проверка

* Добавлен `tests/test_language_review2_fixes.py` для reward, observer multiplicity, PC shapes/devices и IDF, плохих role embeddings/labels, dynamic-role restore и явных refusal-контрактов. Под `tools/limited_run.py` вместе с `tests/test_v21_content_form.py`, `tests/test_language_wiring_credit.py` и `tests/test_organism_core_review_regressions.py`: **32 passed за 4.95 с**, пик **1.71 ГБ** при лимите **2.05 ГБ** (`runs/language_review2_tests_final_20261125.log`). `py_compile` изменённых Python-файлов прошёл.
* Полный набор тестов, CUDA, реальная генерация/обучение, качество free-run и производительность `_recover` не проверялись. Эти 32 теста подтверждают регрессионные контракты указанного контура, но не интеграционный выигрыш модели.

## 38. Аудит `readout_math.py`, `regulators.py`, `banks.py` (25.11.2026)

### Проверенная проводка

```text
generation:
  flat._language_token_components
    → ReadoutMath.predict_next_token_logits (raw sum of readout channels)
    → flat applies logit_scale before fusing with apical/other pathways

training:
  imprint_response_batch_vectorized
    → shared _imprint_ca3_pole → CA3 cue row index
    → register_episode_trace(pole_idx, token IDs)
    → compute each token state → ReadoutRegulators.learn_token
       ├─ DCC ticks once for this active supervised token
       ├─ ACL consumes that readiness when enabled
       ├─ Fisher/MCA/ACL/DCC modulate local update
       └─ per-token plasticity telemetry → batch aggregation
```

### Подтверждённые исправления

* **Одиночный sequence imprint теперь записывает episode trace.** Общая `_imprint_ca3_pole()` используется sequence и batch путями и возвращает фактический индекс после создания, слияния или замены при заполненной ёмкости. Sequence путь регистрирует trace после обеспечения token columns. Если stimulus cue не передан, он связывает trace только с уже найденным CA3 полюсом, прошедшим обычный resonance-порог; без такого полюса trace не выдумывается. Batch-отчёт считает уникальные регистрации и конфликты; конфликтующие ответы на один cue остаются ambiguous и не перезаписывают друг друга.
* **Batch plasticity stats больше не теряются.** Агрегатор переносит Fisher/MCA/ACL/DCC ключи из каждого `learn_token`: счётчики суммируются, минимумы/максимумы сохраняют свою семантику, средние ACL/DCC усредняются по обработанным token states, boolean presence объединяется через OR. Trace регистрации и конфликты включены в результат.
* **У DCC теперь единственный владелец тика.** При включённом DCC каждый `learn_token`, прошедший learning gates и имеющий активные дендритные строки, выполняет ровно один DCC tick — и с ACL, и без ACL. ACL получает уже вычисленную readiness, а не вызывает второй tick. Раньше при выключенном ACL fallback срабатывал только пока `age.sum()==0`, поэтому DCC переставал развиваться после первого токена. Текущий код не делал двойной тик в обычном порядке; review верно указал хрупкий контракт, но основной подтверждённый дефект был в остановке DCC без ACL.
* **Профиль ветвей покрывает все дендритные строки.** Границы блоков строятся делением `c_i*d_dend//n_cols`; остаточные строки больше не теряются при `d_dend % n_cols != 0`. Пустой набор expert gates возвращает пустой профиль.
* **Readout sparse scoring вычисляет активные строки один раз на набор компонентов.** Те же индексы переиспользуются для dendritic/core/SWR матриц. Перенос candidate columns теперь выполняется только при отличии устройства. `predict_next_token_scores(top_k=48)` сохраняет прежний default и позволяет запросить меньший top-k или нулевой результат.
* **CA3 salience telemetry отражает применённый множитель.** `last_consolidated_boost_applied` становится true, когда у выбранного полюса salience multiplier реально больше 1; при базовом коэффициенте остаётся false. Это делает downstream `last_consolidated_schema_boost_used` наблюдаемым.

### Уточнения и оставленные пункты

* `predict_next_token_logits()` намеренно возвращает несмасштабированную сумму каналов: production caller в `flat.py` умножает её на `logit_scale` перед общей fusion. `predict_next_token_scores()` использует ту же шкалу только для ранжирования, где положительный общий множитель не меняет top-k. Поэтому отсутствие множителя внутри primitive не было расхождением live-пути; контракт теперь описан в docstring.
* `_w_eff_cache` нигде не читается — только инициализируется/сбрасывается, поэтому устаревшего эффективного веса от `learn_token()` сейчас получить нельзя. Поле оставлено как неиспользуемый compatibility placeholder; добавлять invalidation без читателя не даёт эффекта.
* `beta` в `clean_up_stimulus_in_ca3_attractor` действительно не входит в текущую формулу, но параметр сохранён для совместимости публичной сигнатуры и документирован как legacy. Удалять его без явной миграции внешних callers не требуется.
* `register_episode_trace` сохраняет token IDs напрямую и не обращается к `tok_to_col`; исходный порядок перед `_ensure_token_col` сам по себе не вызывал KeyError. Sequence путь теперь ставит регистрацию после расширения словаря для ясного контракта, batch путь предварительно обеспечивает словарь до регистрации.
* `resolve_episode_pole`, `get_linked_next_episode_pole` и `_wave_state` — не dead code: на них есть вызовы через публичный `readout.py` wrapper, в том числе из production `flat.py` и `organism_core.py`.
* Разреживание softmax CE через top-k не добавлено: это меняет градиентный сигнал и качество обучения, а не только стоимость. Полная факторизация trajectory-state циклов тоже отложена: CA3 pole registration уже разделён в helper, но sequence и batch state-building имеют разные входы/пакетную семантику. Профиль не показывал, что оставшееся дублирование является узким местом.

### Проверка

* Добавлен `tests/test_parts_review_fixes.py`: unique/ambiguous trace, trace для разрешённого существующего полюса, агрегация plasticity telemetry, ровно один DCC tick на активный token при ACL on/off, покрытие остаточных дендритных строк, один `nonzero` на sparse component set, `top_k` и salience boost flag.
* Адресный набор под `tools/limited_run.py`: новый тест + `test_v19_spiking_language.py`, `test_v19_apical_feedback.py`, `test_v21_acl_wiring.py`, `test_v22_readout_wiring.py`, `test_v22_readout_parts.py` — **70 passed, 27 subtests passed за 17.25 с**, пик **1.66 ГБ** при лимите **2.05 ГБ** (`runs/parts_review_tests_retry_20261125.log`). Первая попытка выявила слишком узкий допуск округления и устаревшее ожидание signature test; допуск исправлен, контрактный тест обновлён с учётом существовавших `h_prev`/`s_emitted` и нового keyword-only `top_k`.
* `py_compile` и `git diff --check` проверены отдельно. Полный pytest, CUDA, generation/checkpoint replay, NLL и latency benchmark не запускались; улучшение качества ответа этими тестами не утверждается.

## 39. Аудит гомеостаза `controller.py` по `homeostasysreview.txt` (25.11.2026)

### Фактическая проводка

```text
IntegratedOrganism.tick() — модельное время в миллисекундах
  └─ каждый homeostasis_interval_ms (по умолчанию 32 ms): _measure_criticality()
       ├─ CriticalityMonitor: глобальное и зональное σ̂; готовность измерения отдельно от априора
       └─ HomeostaticController.regulate(core.moe_cortex, dt_ms=interval)
            ├─ SparselyGatedCorticalMoE.columns → активные CorticalColumn
            ├─ быстрый E/I и ресурсный контур: u_syn, w_pv_in, met_gain
            ├─ USNeuronPool.step() владеет локальной intrinsic plasticity / theta
            ├─ CorticalColumn.step() владеет фактическим локальным iSTDP
            └─ медленная шкала wnorm_every: маскированная нормировка w_slow
```

`regulation_reference_dt_ms` — опорная длительность одного штатного обновления (32 ms по умолчанию). `dt_ms` теперь масштабирует динамику: мультипликативные коэффициенты возводятся в `dt/reference_dt`, добавочное изменение `u_syn` линейно масштабируется временем, а сглаживание использует эквивалентный коэффициент первого порядка `1-(1-rate)^(dt/reference_dt)`. Production передаёт реальный интервал. Опорный интервал остаётся фиксированным при изменении cadence; иначе масштабирование сокращалось бы само с собой.

### Подтверждено и исправлено

* Устранена зависимость силы регуляции от количества вызовов вместо прошедшего модельного времени. Передача нового `dt_ms` из `IntegratedOrganism` и отдельный `IntegrationConfig.homeostasis_interval_ms` теперь проверяемы.
* `zone_effective_sigma` теперь является сглаженным состоянием по последнему доступному наблюдению: сначала глобальному, а после готовности локального σ̂ — локальному. Контроллер постепенно переходит к новому источнику, а не остаётся на глобальном значении. Сами измерения монитора не перезаписываются. Добавлен публичный `CriticalityMonitor.zone_measurement(name)`.
* `zone_report` каждый вызов строится заново, а состояние контроллера ограничивается активными колонками; исключён накопительный хвост после изменения состава коры.
* В отчёт добавлены агрегат `met_gain` как среднее активных колонок и подробный `met_gain_by_column`. `intrinsic_plasticity.rate_ema_mean` возвращает `None`, когда доступных EMA нет; не выдаёт отсутствие данных за нулевую активность.
* Статусы synaptic scaling и weight pathology согласованы: `applied`/`measured`, `no_valid_rows`, `not_due`. Счётчик pathology сохраняет общий `events`, отдельно показывает `explosion_events`, `collapse_events` и число схлопнутых активных строк.
* Прокси отклонения частоты переименован в `istdp_rate_error_proxy`: он не выдаётся за выполненное обновление iSTDP. Фактическое локальное обновление остаётся в `CorticalColumn.step()`.
* Порог здоровой частоты, масштабы регуляции, границы и точность совпадения целей вынесены в `HomeostasisCfg`; добавлена проверка конечности, диапазонов и направления коэффициентов. Сравнение target использует настроенный допуск.
* `regulate(None)` теперь явно падает с `TypeError`. Удалён неиспользуемый `_prev_spikes`; сводная row-weighted статистика масштабирования собирается одним проходом.
* Исправлено поведение ограничителя `w_pv_in`: нижний clamp при уменьшении веса мог поднять legacy/restored значения ниже floor и изменить знак суммарного обновления. На убывающей ветви применяется только безопасный верхний предел, поэтому обновление не превращается в усиление.
* Новые поля `IntegrationConfig` и `HomeostasisCfg` материализуются в `apply_restore_migrations()` при загрузке старого снимка; миграция записывается в `restore_migrations` и не меняет веса.

### Уточнения review и отложенное

* Утверждение, что `dt_ms` игнорировался, подтверждено. Оптимизация с `report_mode`, пакетирование GPU `.item()` и объединение синхронизаций не внедрены: production cadence — 32 ms, полная per-column телеметрия является текущим контрактом, а профиль не показал, что эти операции — значимая стоимость. При появлении GPU-профиля это отдельная оптимизация.
* Исходная гипотеза о «замерзшем» глобальном σ̂ была реальным дефектом переключения источника. Исправление использует настраиваемый плавный переход к локальному измерению; это даёт переходную инерцию, поэтому контрольная σ̂ может временно отставать от сырого сигнала — оба значения теперь отчётливо разделены.
* Hard-coded диапазон 1–5% вынесен в конфигурацию, но это остаётся проектной эвристикой, а не универсальным биологическим критерием. Параметр следует выбирать для конкретного пула/задачи.
* `wnorm_every` по-прежнему задаётся в числе вызовов контроллера, а не в миллисекундах: при production cadence 32 ms значение 200 означает примерно 6.4 s между медленными измерениями/масштабированием. Изменение `homeostasis_interval_ms` меняет этот календарный интервал; переход на накопитель прошедшего времени оставлен отдельным шагом, потому что он меняет контракт `wnorm_every` и требует перенастройки slow-scale эффекта.

### Проверка и границы вывода

* Добавлен `tests/test_homeostasis_review_regressions.py`: эквивалентность одного 32-ms шага и двух 16-ms шагов; неизменный reference dt при cadence 64 ms; миграция отсутствующих полей старого runtime-снимка; переход с глобального на зональное измерение; удаление stale колонок; отсутствующая EMA; агрегирование met gain; согласованность pathology-статусов и разделение видов событий; fail-fast для `None` и ошибочной полярности коэффициентов.
* Под `tools/limited_run.py` прошли новый набор и смежные тесты `test_p0_homeostatic_plasticity.py`, `test_v22_multirate_criticality.py`, `test_p0_ei_pathology.py`: **51 passed за 7.37 с**, пик **1.64 ГБ** при лимите **2.05 ГБ** (`runs/homeostasis_review_tests_verified_final_20261125.log`). `py_compile` прошёл.
* Диагностический прогон 43 существующих тестов сначала обнаружил регрессию от lower-clamp: одно ожидание `w_pv_in` не выполнялось; причина устранена отдельной регрессией. Первый вариант нового теста pathology сам совмещал искусственный взрыв и коллапс в одной строке и не проверял два независимых события; фикстура исправлена, итоговый тест разводит разные строки.
* Полный pytest, CUDA, загрузка настоящего legacy checkpoint, длительное удержание критичности, генерация и качество ответов не запускались. Совместимость полей проверена симуляцией старого runtime-объекта через `apply_restore_migrations()`, а не полным восстановлением checkpoint. Эти исправления закрывают локальные контракты гомеостатического контроллера; улучшение полезной генерации ими не доказано.

## 40. Повторная system validation после изменений wiring и homeostasis (25.11.2026)

### Контрольная точка и процедура

* Повторно восстановлен тот же артефакт `runs/snn_only_wire_check_20261120/checkpoints/ziwago_v20_candidate_1795209429740472100.pt`; SHA-256 файла при проверке: `0b537a5e1ca3ca526be1b252d336afb5df228a711c06056efbde3f0b99618a27`. Сравнение использует сохранённые веса без переобучения; изменившееся поведение проходит через текущий код восстановления и перечисленные ниже restore migrations.
* Acceptance запущен на `data/hf/squad/language_v19_v9_squadfull/acceptance.json`: 20 случаев, runtime v20, decision budget 64 ms, max_tokens 32; selection в отчёте — `source_order`. Важно: старый отчёт `runs/p0_acceptance_budget64_20261121.json` выбирал `shortest_reference`, поэтому две двадцатки не идентичны. Их различия по числу входов в decoder и 0/80 против 38/80 в отдельном fast-path probe нельзя интерпретировать как paired improvement/regression. Пик RAM текущего запуска — 4.77 ГБ при лимите Job Object 6.84 ГБ. Отчёт: `runs/p0_system_validation_20261125.json`; лог: `runs/p0_system_validation_20261125.log`.
* Для локальной динамики проведена отдельная проба с корректно выровненным временем контроллера: 6 500 шагов, 32 нейрона, seed 20261121, профиль `rotating_sparse`, cadence гомеостаза 32 ms. Отчёт: `runs/p0_system_column_dynamics_6500_dtaligned_20261125.json`. Это короткий probe, а не миллионно-шаговый критерий.

### Результаты end-to-end генерации

* Принятых ответов **0/20**, покрытие классификацией отказов **100%**; acceptance gate не пройден. Классы отказов пересекаются: `ungrounded_output=19`, `zero_features=19`, `channel_conflict=7`, `eos_failure=3`, `generation_not_started=1`, `grounding_gate=1`, `non_neural_response_route=1`.
* Основной beam decoder вошёл в работу в **19/20** случаях и выдал суммарно **209 токенов**. Это текущее измерение; его нельзя напрямую сравнивать с 2/20 в отчёте 21.11, поскольку там использовалась другая selection policy и другой набор из той же acceptance source.
* На 19 записях с измерением evidence PC изменял победителя в **11/19**, readout — в **10/19**; средние `winner_contribution` равны 0.2888 и 0.0612 соответственно. Spiking, episodic, syntax и EOS имели нулевой `winner_contribution` и ноль изменений победителя. Это свидетельствует о фактическом влиянии PC/readout на ранжирование, но не о корректности ответа.
* Отдельная однотиковая проба `present_fast → SparselyGatedCorticalMoE → SpikingLanguageLoop` дала **0/80** токенов со спайками и **0/80** с ненулевыми projector features. В отчёте 21.11 было 38/80, но на другой выборке; до парного повторения это только описательные значения.
* Pool C получил 320 языковых payloads, из них 80 связанных; совпало 5 префиксов, положительных голосов и кандидатов Pool C — **0**. Статусы retrieval: `no_matching_continuation=15`, `no_recall=3`, `no_positive_similarity=1`. Эпизодный вход до retrieval доходит, но не даёт продолжение для shortlist.
* Для того же checkpoint baseline отчёт содержал две restore migrations; текущий restore записал шесть: `action_decision_budget`, `language_episode_dht_links`, `chemistry_path_policy_centering`, `synaptic_decay_policy`, `synaptic_polarity`, `spiking_feature_telemetry`. Это подтверждает изменение runtime-проводки/миграции при неизменном файле весов; само наличие migration не доказывает полезный эффект канала.

### Спайковая динамика и локализация

* В отдельном 6 500-шаговом probe firing rate составил **1.4125%**, активная доля шагов — **28.75%**, максимальная серия молчания — **54 шага**, состояние конечное. Все 7 окон сообщили E/I alarm; целевой коридор 1–5% соблюдён по среднему, но целевые 3% не достигнуты, а патологический E/I баланс остаётся. `criterion_evaluable=false`: 6 500 шагов недостаточно для заявленного критерия 10⁶ шагов.
* Сопоставимый отчёт 21.11 для того же 6 500-шагового probe показывал firing rate **4.3361%**, active-step fraction **49.65%**, максимум молчания **3 шага**, **0** pathology triggers. Поэтому после учёта времени вызова контроллера остаётся измеримая локальная регрессия, а не просто ошибка единиц `dt_ms` в тестовом стенде. Первый отчёт 25.11 был получен до исправления cadence и не используется для сравнения.
* В 160 колонковых измерениях integrated fast path текущие средние: `threshold_eff=-54.42 mV`, soma `=-65.21 mV`, gap `=10.79 mV`; baseline 21.11: `threshold_eff=-66.51 mV`, soma `=-72.99 mV`, gap `=6.48 mV`. Порог сдвинут вверх сильнее, чем мембранный потенциал. Это согласуется с нулём спайков и делает адаптивный порог/ALIF и причинный вклад homeostasis первым объектом matched A/B; корреляция пока не доказывает единственную причину.

### Вывод и ограничения

* **Wiring восстановлен частично:** запрос доходит до нейронного beam, PC/readout реально влияют на победителя, restore migrations применены. **Спайковый, эпизодный и syntax/EOS каналы не имеют измеримого голоса в текущем acceptance**, а полезная генерация не проходит ни один из 20 случаев.
* Это проверка тех же сохранённых весов под новой runtime-реализацией, а не сравнение переобученных checkpoint. Интегрированный ноль спайков и ухудшение короткого E/I probe блокируют вывод «система восстановлена». Следующий узкий эксперимент — matched A/B пороговой калибровки и ALIF на одинаковых входах, затем повторить тот же acceptance и отдельно проверить retrieval shortlist.
* Комплексный pytest, CUDA/GPU путь, миллионно-шаговая устойчивость и обучение в этой проверке не запускались. Это не пройденные критерии; запускать их параллельно с тяжёлым прогоном не следует.

## 41. One-epoch fine-tune того же v20 checkpoint и парная генерация (25.11.2026)

### Протокол

* Исходный checkpoint из §40 дообучен штатным `run_ziwago_v19.py`, runtime v20, `training_modules=joint`, одна эпоха. Исходник не перезаписывался: SHA до и после `0b537a5e1ca3ca526be1b252d336afb5df228a711c06056efbde3f0b99618a27`, поле trainer `source_checkpoint_unchanged=true`.
* В обучении использованы 20 SQuAD train-пар из `language_v19_v10_focused`, с уникальными семействами и без пересечения с закреплёнными 20 acceptance prompts. Acceptance subset сохранён в том же порядке, что и baseline §40 `source_order`; его семейства не пересекаются с обучающими. Входы и selection описаны в `runs/p0_checkpoint_finetune_20261125/data/selection_manifest.json`.
* Trainer сохранил отдельный непринятый candidate `runs/p0_checkpoint_finetune_20261125/output/checkpoints/ziwago_v20_candidate_1795632074280891500.pt`, SHA-256 `cb82dd30e1255f96f844426f80db9fb8696729ef597b9ce884f326dcaade807e`. Исходный checkpoint сохранён; `--promote` не применялся.
* Обучение завершилось за **27.5 мин**, пик RAM **5.09 ГБ** при лимите Job Object **6.84 ГБ**. Логи: `runs/p0_checkpoint_finetune_20261125/train_limited.log`; отчёт trainer: `runs/p0_checkpoint_finetune_20261125/output/v20_acceptance_1795632336481799000.json` и progress: `.../v20_training_progress_1795630779100535300.json`.

### Что изменило обучение

* Принято **20/20** пар, 653 BPE-токена; отклонённых обучающих записей 0. Dendritic pairs = 20, обученных dendritic tokens = 437, EOS targets = 20, PC targets = 417, hippocampal episodes = 19, BA44 connector updates = 7.
* Из 437 спайковых token updates **171** получили ненулевые нейронные спайковые признаки (39.1%), **120** — ненулевые L5-признаки. Следовательно, обучение активировало спайковый контур, который в исходном checkpoint на прежнем live acceptance probe был нулевым.

### Парный результат до/после на одних и тех же 20 запросах

Источник baseline — `runs/p0_system_validation_20261125.json`; post-training — `runs/p0_checkpoint_finetune_20261125/p0_generation_after.json`. Здесь совпадают checkpoint lineage, 20 prompts, их порядок, budget 64 ms и max_tokens 32.

| Метрика | До fine-tune | После fine-tune |
|---|---:|---:|
| Принятые ответы | 0/20 | 0/20 |
| Beam decoder вошёл в работу | 19/20 | 19/20 |
| Токены beam | 209 | 184 |
| Спайки в реальных response-token traces | 0/223 | 173/197 (87.8%) |
| Responses хотя бы с одним спайком | 0/20 | 19/20 |
| Отказы `ungrounded_output` | 19 | 19 |
| Отказы `eos_failure` | 3 | 10 |

* В том же post-training harness отдельный однотиковый prefix probe (`present_fast`, первые surface-токены промпта) дал **15/80 = 18.75%** токенов со спайками и projector features — ниже целевого 80%. Это другой входной режим, чем реальные токены ответа: у response traces доля спайков 173/197 = 87.8%. Обе метрики показываются раздельно; одна не подменяет другую.
* В response evidence спайковый канал имел средний `winner_contribution=0.3868` и менял победителя в **11/19** измеренных beam-ответах. PC менял победителя в 6/19, readout — в 3/19; syntax имел средний вклад 0.00041 без побед, episodic и EOS — нулевые вклады. Это свидетельствует, что после fine-tune спайковый канал не только активен, но и влияет на ранжирование кандидатов.
* Полезная генерация **не улучшилась**: acceptance остался **0/20**, все 19 нейронных ответов не прошли grounding; EOS-ошибок стало 10 против 3 до обучения. В ответах наблюдались фрагменты/повторы. Встроенный trainer gate также отклонил candidate (`passed=false`, `available=false`, `substantive_responses=0`, `refusal_rate=1.0`); candidate не принят.
* Held-out NLL недоступен на всех 4 диагностических строках (это первые 4 из 20 acceptance cases) из-за reference вне словаря/позиционного окна. На train NLL доступен на всех 4 sampled diagnostic rows (диагностика берёт первые 4 из 20 обученных примеров): mean 6.301 nats, token error 93.1%. Это слабая train-диагностика, не evidence обобщения.

### Вывод и следующая локализация

* Дообучение восстановило измеримую спайковую активность в ответном токенном цикле и дало этому каналу голос в выборах. Полезный ответ при этом не восстановился; повышенные EOS-ошибки указывают на отдельный сбой завершения, а нулевая память Pool C/syntax evidence из §40 остаётся нерешённой.
* Сейчас неправильно формулировать диагноз как «организм вообще не спайкует»: он спайкует в реальном generation trace; недостаточна однотиковая prefix-проба и не восстанавливается grounded completion. Teacher-forced абляция на первых пяти cases дала 0 compatible targets. Отдельная проверка покрытия всех 20 references показала OOV-токены в каждом, поэтому `spiking_off` paired-NLL/accuracy не измерен; это отсутствие валидной цели, а не нулевой эффект канала. Проверки: `runs/p0_checkpoint_finetune_20261125/channel_ablation_top5.json`, `runs/p0_checkpoint_finetune_20261125/ablation_eligibility.json`.
* Для причинного теста полезности нужна свободная генерация с per-channel выключателем, одинаковым prompt/seed и восстановленным исходным состоянием; teacher-forced scorer на этих held-out references неприменим. Альтернативно можно отдельно собрать совместимый in-vocabulary диагностический набор, но он не заменит acceptance. До такого теста измерения `winner_changed=11/19` показывают голос канала, но не доказывают, улучшает ли этот голос ответ.
* Источники: `runs/p0_checkpoint_finetune_20261125/p0_generation_after.json`, `runs/p0_checkpoint_finetune_20261125/generation_after_limited.log`, `runs/p0_checkpoint_finetune_20261125/output/v20_acceptance_1795632336481799000.json`, `runs/p0_checkpoint_finetune_20261125/ablation_eligibility_limited.log`. Обучение ограничено одной эпохой и 20 примерами; full-corpus learning, held-out NLL и checkpoint promotion не выполнялись.

## 42. P0–P1: целевая схема зональной химии и рекуррентного spiking mesh (26.11.2026)

### Статус и граница утверждений

Этот раздел фиксирует согласованную **целевую логику**, а не описывает уже подключённый production-путь. В разделе 42.2 текущие реализации отделены от целевых интерфейсов. До P2 не заявлять mesh, зональную химию, REC или единый spike-to-token путь как реализованные механизмы.

### 42.1 Целевая проводка

```mermaid
flowchart LR
    INPUT[Вход и временной контекст] --> ZONES[Экспертные зоны: MoE + колонки + дендриты]
    TDR[TDR / SAZ: адресация fast memory] --> FM[Извлечённый эпизод]
    FM --> ZONES
    CHEMZ[Локальная химия каждой зоны: отдельный поток] --> ZONES
    ZONES -->|источник-меченные спайки во времени| MESH[Рекуррентный synaptic mesh]
    CHEMZ -->|те же зональные состояния, отдельно| MESH
    CHEMG[Общее состояние глобальной химии] --> MESH
    REC[REC: рекуррентное самонаблюдение] -->|рефлексивные спайки| MESH
    INPUT --> REC
    MESH -->|mesh-состояние и ошибки следующего тика| REC
    TOKEN_PREV[Предыдущий выходной токен] --> REC
    MESH -->|единый временной популяционный паттерн| VEC[Сборка vec с сохранением времени]
    VEC --> DEC[Обученный выходной decoder]
    DEC --> TOKEN[Выходной токен]
    TOKEN --> REC
    TOKEN --> INPUT
    MESH -->|следы опыта| FM
```

Стрелки REC и token feedback замыкают цикл **между тиками**. Порядок вычислений одного тика может быть последовательным; состояние организма при повторении тиков рекуррентно. REC — функциональная роль, которую можно реализовать распределённой популяцией внутри mesh, сохранив отдельное состояние и телеметрию.

### 42.2 Текущее состояние кода и целевое изменение

| Узел | Что есть сейчас | Что фиксирует целевая логика |
|---|---|---|
| Экспертные зоны | `SparselyGatedCorticalMoE` маршрутизирует столбцы, принимает общий контекст модуляторов и векторы `zone_atp` / `zone_ado`; из локальных значений вычисляются `lambda_atp` и `a1_gain` (`cortex/moe_cortex.py`, `SparselyGatedCorticalMoE.step`). | Каждая зона сохраняет собственный динамический химический вектор и отдаёт его mesh вместе со своими спайками. MoE определяет участие/маршрут зон; его gate не используется для постфактум сложения токенных голосов. |
| Химия | `OrganismPhysiology` владеет глобальным `V20ChemState`, а также зональными `zone_atp`, `zone_ado`, `zone_load` (`organism/physiology.py`). Набор основных медиаторов пока глобальный; одинаковые scalar-поля попадают в `_mod_ctx` столбцов, тогда как ATP/ADO — зональные. | Ввести два сохраняемых потока: `C_z(t)` для каждой зоны и отдельное глобальное состояние `C_g(t)`. Глобальный summary не удаляет локальные векторы и не заменяет их необозначенной суммой. Химия влияет на параметры путей, дендритов, конкуренции и пластичности, не выставляя token logits. |
| Выход зоны | `MoECortexOut` возвращает `combined_spikes` и `combined_l5_drive`; активные ответы складываются с `gating_weights` (`moe_cortex.py:1529-1576`). Есть межколоночные связи, фазовый router и Bio-RWKV, но это ещё не mesh-контракт по источнико-меченным событиям плюс химии. | До слияния сохранять событие/растр каждой активной зоны с `zone_id` и временем. L5 остаётся внутри локальной нейронной/дендритной обработки; прямой аналоговый L5 обход к выходному decoder не входит в целевой контракт. Существующие межколоночные связи сначала картируются на будущую топологию mesh. |
| Dwell и время | `IntegratedOrganism.present()` усредняет `combined_spikes` и `combined_l5_drive` по ticks, затем отдаёт итоговый `MoECortexOut` (`organism/integrated.py:286-346`). | Общий интерфейс возвращает временные кадры/спайковый event list. `present_fast()` производит короткую траекторию того же типа; полный dwell — более длинную. Усреднение до mesh запрещено, если оно теряет тайминг и идентичность зоны. |
| Fast memory / TDR | `TokenCandidateIndex` в `cognition/language/tdr.py` строит лексический shortlist. Эпизодическая память принадлежит `DualHippocampus`; сейчас эти механизмы имеют разные контракты. | TDR/SAZ — адресация и извлечение fast memory. Эпизод возвращается как cue/последовательность для экспертных зон и mesh. Он не становится отдельным голосом decoder и не блокирует токен через shortlist. Не отождествлять текущий TDR shortlist с fast memory без явного нового call edge. |
| REC | `SONReflectiveColumn` уже имеет рекуррентные `v_son` / `r_son` и состояние мысли. В основном token loop `observe_and_reflect_step()` вызывается после выбора кандидата, получает `candidate_token_vec64` и может участвовать в sentence-stop (`flat.py:2967-2991`, `3104-3127`). | Использовать SON как исходный субстрат для REC после ревизии контракта. REC читает вход, предыдущий выданный токен, предыдущее состояние mesh и `C_g`; он выдаёт наблюдающие спайки обратно в mesh. Он не оценивает ещё не выбранные слова и не становится скрытым token/EOS veto. |
| Вектор 256D | `PredictiveCodingCorticalReadout` имеет `d_state=256`, строит своё состояние из 64D topic/L5 и token embeddings (`cognition/language/predictive_readout.py`). Основной query в language path — 64D. | 256D-вектор считается допустимым внутренним представлением/adapter, но сначала указать его владельца и источник. Не считать существующий PC state автоматически «mesh vec» и не подавать его в decoder как параллельный содержательный голос. |
| Выход | `SpikingLanguageLoop` усредняет `combined_spikes` и `combined_l5_drive`, нормирует и применяет `w_projector` к переданным token IDs (`cortex/spiking_language.py:66-109`). `flat.py` складывает `readout`, `spiking`, `pc`, `episodic` (`organism/flat.py:1925-1929`). | `vec` читает временной паттерн mesh; один обученный decoder переводит его в распределение/токен. Остальные модули воздействуют на состояние до decoder. TDR может помочь адресовать вычисление, но не иметь права исключить достижимый выход. |

### 42.3 Контракт одного временного шага

Обозначения целевого интерфейса:

* `X_t` — текущий вход и рабочий временной контекст, включая предшествующий токен;
* `R_t` — cue извлечённого fast-memory эпизода;
* `C_z(t)` — химический вектор зоны `z`; `C_g(t)` — отдельное глобальное состояние химии;
* `E_z(t)` — спайковый raster/event stream зоны с `zone_id` и временем;
* `H_mesh(t)` и `H_rec(t)` — краткосрочные рекуррентные состояния mesh и REC;
* `E_mesh(t)` — события, порождённые самим mesh; `Y_t` — токен decoder.

Порядок обновления:

1. `OrganismPhysiology` остаётся единственным владельцем часов и выдаёт согласованный snapshot `C_g(t), {C_z(t)}`. Зональные и глобальные поля имеют tick/version stamp; потребитель не смешивает значения разных тиков.
2. TDR/SAZ адресует fast memory по текущему контексту и возвращает `R_t`. Retrieval становится входом соответствующей зоны/mesh, а не token-logit поправкой.
3. REC наблюдает `X_t`, предыдущий output `Y_(t-1)`, `C_g(t)` и доступную сводку `H_mesh(t)`. Рекуррентное состояние REC порождает свой event stream `E_rec(t)`.
4. Каждая зона обрабатывает `X_t`, `R_t`, локальное состояние и `C_z(t)`. MoE routing определяет активные зоны. Внутри зоны остаются локальная химия и 7-уровневая дендритная интеграция; наружу зона выпускает `E_z(t)`.
5. Mesh совместно обновляет рекуррентное состояние по предыдущему `H_mesh(t)`, источнико-меченным `{E_z(t)}`, `E_rec(t)`, раздельным `{C_z(t)}` и `C_g(t)`. Химия действует на принадлежащие путям параметры сети; совместимость возникает в динамике mesh, а не в сумме token scores.
6. `vec` собирает последовательность событий mesh за интервал обработки и сохраняет временную/популяционную структуру. Обученный decoder выдаёт `Y_t`. EOS наблюдается как один из возможных токенов, без отдельного жёсткого критерия завершения качества.
7. Выданный `Y_t`, prediction error, novelty/value и расход ресурсов входят в следующий шаг REC/физиологии и в протокол записи fast memory. Это замыкает поколение, химию и опыт.

Если для одного токена сеть делает несколько mesh ticks, decoder читает их последовательность. Один токен не приравнивается к одному аппаратному тику; dwell/частота событий определяют вычислительное время и доступную динамику.

### 42.4 Предлагаемые типы данных и состояние

P1 вводит явные контракты, окончательные имена можно выбрать при реализации:

```text
ChemicalSnapshot:
  tick_id, global_state C_g, zone_state[z] = C_z

ZoneEventFrame:
  tick_id, zone_id, spike_raster_or_events, route/participation metadata

MeshRuntimeState:
  recurrent membrane/activity state, small synaptic dynamics,
  REC state, rolling mesh event window, last consumed tick_id

MeshOutput:
  event stream or [T, population] raster, vectorized state,
  source/time telemetry, prediction-error observations

MeshVectorFrame:
  tick_id, vec_t in R^256, derived only from that tick's mesh population events
```

В `ZoneEventFrame` нельзя складывать спайки разных зон до mesh. `vec_t` собирает популяции mesh и сохраняет отдельные временные кадры `[T, 256]` для decoder; это не усреднённый `combined_spikes`. В химическом snapshot нельзя подменять отсутствующие зональные нейромедиаторы копиями глобальных скаляров. P1-контракт `C_z` начинается с реально существующих `ATP_z`, `ADO_z`, `load_z`; `C_g` передаёт глобальные медиаторы и фазу организма. Новые зональные химические поля добавляются только вместе с динамикой и владельцем в `OrganismPhysiology`.

Начальное определение эффективной химии зоны: `C_z(t) = [C_local_z(t), R_z(C_g(t))]`, где `C_local_z` содержит локальные ATP/ADO/load, а `R_z` — зонально-специфическая receptor-response проекция общего набора медиаторов. Так одна общая концентрация и разные профили рецепторов создают разные зональные входы без копирования global scalar под видом независимой концентрации. Если позже вводятся отдельные локальные пулы медиаторов, их динамику и владельца добавляет `OrganismPhysiology`.

Для зоны `z` mesh получает отдельный bounded actuator vector `A_z(t) = policy_z(C_z(t), C_g(t), context_t, error_t)`. Его допустимые компоненты — гейн выбранных синаптических путей, порог/возбудимость, локальный E/I-баланс, временное окно интеграции, plasticity eligibility и gain исходящих mesh-рёбер. Конкретная маска actuator-параметров у зон может отличаться; policy не выдаёт token scores. `C_g` действует как общий фон mesh, `C_z` сохраняет адресность зоны.

Краткосрочное `MeshRuntimeState` должно попадать в ветвление/восстановление генерации. Большие статические синаптические матрицы и обучающие следы остаются общими весами, а не клонируются в каждый token snapshot. Новые постоянные поля проходят `apply_restore_migrations()` с записью в `restore_migrations` по §8.2.

### 42.5 P0/P1-решения и проверяемые инварианты

**P0 — логика и карта:**

1. Указать владельца `C_g`, каждого `C_z`, `H_mesh`, `H_rec`, fast-memory cue и decoder weights/state.
2. Для каждого края схемы записать producer, consumer, частоту/tick, размерность, device и участие в inference/training/sleep.
3. Разделить два значения TDR: действующий `TokenCandidateIndex` как shortlist и целевой интерфейс адресации fast memory. Зафиксировать retrieval ID/score из `DualHippoOut` и спроектировать episode-to-cue adapter для `R_t`.
4. Картировать существующие `inter_column_32x32`, Bio-RWKV, phase router, SON/GW/MetaHead: что становится частью mesh, что входит в REC, что остаётся отдельным системным регулятором. Дублирующие конкурирующие feedback-контуры не добавлять.
5. Зафиксировать, что `C_z` — различимый второй поток, а `C_g` — отдельное общее поле mesh; химия не генерирует token scores и не содержит словарных правил.

**P1 — интерфейсы и логика тика:**

1. Согласовать `ChemicalSnapshot`, `ZoneEventFrame`, `MeshRuntimeState`, `MeshOutput` и владельца их tick clock.
2. Сохранить источник/время спайков и выходы зон до объединения; dwell возвращает серию кадров.
3. Определить REC как рекуррентную наблюдающую популяцию с входами input, предыдущий output, mesh state и global chemistry; её спайки входят в mesh.
4. Установить decoder на выходе mesh; удалить прямые token-logit голоса у TDR, памяти и отдельных экспертов из целевого пути.
5. Определить границу runtime snapshot: branch-specific краткосрочная динамика сериализуется; общие большие веса не копируются на каждой ветви.

Инварианты P0/P1 проверяются трассами причинности: один chemical snapshot соответствует одному tick; source/time зональных событий переживает путь до mesh; изменение локальной химии изменяет параметры только нужной зоны/её путей; global chemistry доходит до общего mesh-перехода; REC получает уже выданный предыдущий токен; decoder читает mesh events; TDR retrieval приходит до mesh и не блокирует decoder. Это проверки проводки и логики, не приёмка полезной генерации.

### 42.6 Зафиксированные решения и вопросы перед P2

* **Зональная химия:** первый P1 проход использует локальные ATP/ADO/load и отдельное глобальное поле медиаторов. Локальные transmitter-поля расширяются после добавления их собственной зональной динамики; копировать глобальные значения в каждую зону под видом локальной химии нельзя.
* **256D:** целевой `MeshVectorFrame.vec_t` имеет ширину 256 и представляет популяции mesh на одном тике; decoder читает последовательность этих кадров. Существующий `PredictiveCodingCorticalReadout.d_state=256` имеет другую семантику и напрямую ему не эквивалентен; потребуется обучаемая проекция mesh events → `vec_t`.
* **L5:** базовый mesh получает спайки зон. L5 и аналоговые сигналы остаются внутри локальной обработки; они могут воздействовать на mesh только после доказанного преобразования в спайковое представление, без обхода к decoder.
* **Fast-memory edge:** текущий `TokenCandidateIndex` — lexical candidate index, а не эпизодическая fast memory. P0 выбирает `DualHippoOut.recalled_episode_ids` + `recall_scores` как индекс retrieval, а `DualHippoOut.hippo` / связанный CA3 trace — как содержание для кодирования `R_t`. Нужен отдельный adapter, который связывает стабильный DHT episode ID с эпизодным payload и возвращает episode cue/sequence. `DualHippocampus.language_evidence()` остаётся legacy/диагностическим token-vote путём и не используется mesh как выходной голос.
* **Mesh topology и REC mapping:** до P2 нужно пройти рёбра `inter_column_32x32`, фазовый router, Bio-RWKV и SON/GW/MetaHead и определить повторно используемые связи, внутренние REC-проекции и контуры, которые нужно вывести из прямого token path. Новая топология не дублирует существующие feedback без явной причины.

До закрытия вопросов про fast-memory edge и карту существующих обратных связей P2 не добавляет production mesh и не переключает генератор. Код и runtime-поведение данным разделом не изменены.

## 43. P0-инвентаризация перед mesh: реальное использование и решение о переносе (26.11.2026)

### Метод

Классификация ниже опирается на найденные producer→consumer вызовы и известные измерения. «Вызван» означает живой call edge; это не доказательство полезности. «Перенести» означает перенести функцию/сигнал в целевую общую динамику, а не механически вложить объект или сохранить текущую формулу. Удалений и изменений runtime-кода в этом аудите нет.

### Текущие пути и целевое решение

| Контур | Фактическая проводка и граница эффекта | Решение для целевой схемы |
|---|---|---|
| **CorticalColumn + 7-уровневые дендриты** | Каждый столбец содержит local recurrent/feedback синапсы, пирамидальные и интернейронные состояния, `DendriticTree` с deep-7level при текущей конфигурации. `column.step()` получает feedforward и feedback вход; локальные ATP/ADO и глобальные актуаторы читаются в пределах колонки. | **Сохранить как вычислительные зоны.** Это локальный генератор событий и химически модулируемая интеграция. Не добавлять рядом второй «эксперт», который повторяет ту же локальную функцию на векторных logits. |
| **MoE routing** | `w_router @ x`, homeostatic threshold, внешняя `routing_bias` и lag-router сигнал выбирают top-2/3 зоны. `gate_weights` также масштабируют plasticity/VIP внутри колонки и затем сейчас участвуют в объединении выходов. Поле `domain_tag` содержит ручные тематические бонусы, но обычный `IntegratedOrganism.tick()` его не передаёт. Полный dwell фиксирует набор активных зон после первого тика через `route_lock`. | **Сохранить только функцию рекрутирования зон** как часть mesh-входа. Gate должен управлять участием/путями зоны, не быть коэффициентом постфактум token vote. Ручные `domain_tag` бонусы не переносить. Route lock считать отдельной ограничивающей политикой dwell, а не свойством mesh; вернуть динамическую конкуренцию между тиками. |
| **`inter_column_32x32`** | Конструктор создаёт два направленных edge на зону: `i→i+1` и `i→i+2` (`moe_cortex.py:1207-1217`). Живой step извлекает только `(cid-1, cid)` (`:1548-1552`): используются 8 ring-edge, а все 8 `i→i+2` в этом пути не читаются. Вызванный edge подаёт предыдущие спайки как `x_fb_32` и получает local STDP (`:1567-1570`). | **Не переносить весь объектный набор автоматически.** Действующий predecessor edge — кандидат на mesh-рёбра, если совпадёт с целевой топологией. Невостребованные `i→i+2` — не часть подтверждённого mesh; их судьбу решить после определения topology, не считать уже существующей рекуррентной связью. |
| **Lag/dwPLI router** | Из `_last_col_spikes` вычисляет задержанные фазовые/направленные статистики; для предыдущих активных зон добавляет `0.45 * causal_mat[prev_c]` к logits маршрутизатора (`:1389-1395`). Это upstream-выбор зон, не консолидация событий в mesh. Код отдельно ограничивает утверждение об инвариантности общим аддитивным phase offset. | **Сохранить измерение синхронизации как кандидатный сигнал mesh-рекрутирования.** Не оставлять вторым независимым маршрутизатором, если mesh уже моделирует межзонную синхронизацию. Отдельный полезный эффект coefficient `0.45` не подтверждён имеющейся причинной абляцией. |
| **`DiscretePredictiveCodingBarrier`** | Из непрерывной ошибки и top-2 synaptic support вычисляет бинарный pin и метку `PROBE/ATTEND/STOP` (`:413-455`). На live пути pin влияет на `Bio-RWKV`; `action_mode` сохраняется в `MoECortexOut`, но отдельная реализация действия PROBE/сброса из этой метки в token path не обнаружена. | **Не переносить как hard hallucination wall или output gate.** Оставить измеряемые непрерывные ошибки/контраст как вход REC/mesh. Бинарная метка может остаться только если станет нужным производным сигналом с явным потребителем; иначе это лишний классификатор поверх той же ошибки. |
| **Bio-RWKV recurrence** | При `enable_bio_rwkv=True` вызывается на каждом MoE tick с `x_t`, cortical error, binary pin и NE. Возвращает аналоговый context vector; в активных столбцах в `v_a` добавляется его единый mean, умноженный на 8 (`:1597-1611`). Опциональный `dht_exact_vec` у функции есть, но текущий MoE caller его не передаёт. | **Не сохранять как параллельный recurrent brain рядом с mesh.** Его временное состояние/обучаемая recurrence — кандидат для переноса внутрь mesh/REC только в том объёме, где она даёт независимую функцию. Скалярный apical broadcast и неиспользуемую DHT arbitration ветвь не переносить как есть. |
| **`OrganismPhysiology` и зональная химия** | Это единый владелец времени и глобального `V20ChemState`. Локальные поля сейчас `zone_atp`, `zone_ado`, `zone_load`; в колонку передаются зональные ATP/ADO, из них получаются `lambda_atp` и `a1_gain`. Глобальные медиаторы передаются в `_mod_ctx` как общие scalars. | **Сохранить как единственный владелец химического состояния и часов.** Зональный mesh-поток строить из настоящих local fields и рецепторного ответа зоны на global mediators. Не создавать в mesh вторую копию `chemistry.update()` или отдельные неавторитетные концентрации. |
| **Volume/extended chemistry** | 37-agent extended chemistry обновляется по измерениям прошлого тика; `histamine`, `nmda_gain`, `vth_shift`, `gaba_tonic`, `ahp_block`, `rate_ceiling`, `bdnf`, `p_release` передаются колонкам через `_mod_ctx` (`integrated.py:768-791`). Volume path передаёт NO-LTP в `GenesisSynapse.learn` и ECB eject в recurrent synapse resource. `H2S` имеет telemetry, но живого cortical consumer нет (`:826-841`). | **Сохранить реально потребляемые клеточные эффекты**, переописав их как zone/edge actuators mesh. Поле `H2S` не переносить в mesh до появления конкретного потребителя. Обновления по измерениям прошлого тика сохранить как временной контракт; зоны должны получать своё рецепторное действие, а не одинаковый общий выход по умолчанию. |
| **Logit-level chemistry + `chemistry_path_policy_weights`** | `_raw_neuromod_gains()` меняет readout/spiking/PC gains, TDR budget и EOS logit; обучаемая матрица `[4,3]` учится предпочитать три существующих token-logit пути (`flat.py:1332-1460`, `1771-1779`). Это политика выбора между голосами. | **Не переносить эту матрицу как контроллер mesh.** Её target semantics — старые logit heads. Зональную `policy_z` проектировать заново с действиями на параметры зоны/ребра и химическое состояние; token gains, TDR budget и EOS offset вывести из целевого генерационного контура. |
| **SON / GW / MetaHead / AST** | `SONReflectiveColumn` имеет собственное рекуррентное `v_son/r_son`; generation path вызывает `observe_and_reflect_step()` после выбора кандидата и подаёт туда embedding уже выбранного token. SON может выставить sentence-stop. На organism tick GW получает `l5_feedback` и input; его broadcast идёт в следующий cortical tick, MetaHead формирует confidence/replay priority, AST gain становится следующим routing bias (`integrated.py:594-605`). В token path обычно используется кэш `organism_reflection`, а не отдельная вторая копия GW/MetaHead. | **Сохранить функцию REC, свести её в одно распределённое рекуррентное состояние.** SON — основной нейронный субстрат-кандидат; GW/MetaHead/AST дают только те состояния/гейты, которые нужны этой обратной связи. Убрать post-selection word evaluator и sentence-stop veto; предыдущий выданный token и chemistry входят в следующий REC tick. Не создавать ещё один observer поверх SON/GW без отдельной функции. |
| **Fast memory / TDR / episode votes** | `DualHippocampus.tick()` обновляет episodic Hippocampus, Laplace working state, θ-γ indexer и verifier. `_episodic_language_votes()` преобразует recall в candidate token votes; `TokenCandidateIndex` строит lexical shortlist. Метод `DualHippocampus.fast_context()` существует, но call site в репозитории не найден. | **Сохранить память и один retrieval route в mesh.** Использовать стабильные episode IDs/recall scores для CA3/episode cue adapter; память активирует зоны и mesh. Убрать прямые Pool-C token votes и не называть `TokenCandidateIndex` самой памятью. `fast_context()` пока не считать живым входом до подключения и измерения. |
| **Readout heads: dendritic, PC, spiking, episodic** | В генерации строятся четыре candidate-aligned vectors и складываются; PC выбирает собственные кандидаты из top-48 `readout + cortical`; TDR уже ограничил словарь до вызова спайкового readout. После этого BA44 может bias-ить кандидатов, затем добавляется chemistry EOS offset (`flat.py:1845-1963`). Матched trace 25.11: spiking channel менял beam winner на 11/19 позиций, но полезная генерация на этом fine-tune не восстановилась; причинный вклад в полезность не установлен (§41). | **Оставить один token boundary — decoder mesh-паттерна.** Сохранить отдельные readout-механизмы как внутренние cue/teacher/learning signals лишь если у каждого будет конкретный вход в zones/mesh. Ни один из них не остаётся независимым token-logit голосом. Спайковый projector может послужить исходной readout-заготовкой, но текущий усреднённый spike+L5 feature contract не является целевым temporal decoder. |
| **BA44, syntax bias и остановки** | BA44 stack/context влияет на TDR query и dwell; `modulate_snn_candidates()` добавляет post-score candidate bias. EOS также может получить химический logit offset. SON и sentence-boundary control могут остановить beam после punct. | **Сохранить структурное состояние как контекст до mesh.** Убрать BA44 post-logit veto/bias и SON punctuation stop из основного выхода; граница/завершение читается единственным decoder из состояния сети. Это не означает удаления синтаксической памяти или кадров. |
| **Dwell и runtime state** | `present()` усредняет многотиковые outputs; branch snapshots сохраняют neural state без больших synapse matrices, чтобы beam не раздувал RAM. | **Сохранить экономное ветвление и ресурсные ограничения.** Mesh получает кадры до усреднения; snapshot содержит различающееся между ветвями краткосрочное mesh/REC/chemistry state, а общие матрицы остаются вне per-branch копий. |

### 43.1 Минимальная целевая топология после инвентаризации

```text
Один authoritative OrganismPhysiology
  ├─ C_g(t) + локальные C_z(t) → zone actuators и synaptic mesh
  └─ часы / фазовые переходы / plasticity window

Fast-memory adapter (DualHippocampus retrieval IDs → episode cue)
  └─ cue входит в экспертные зоны; не создаёт token vote

Экспертные зоны (MoE selection → CorticalColumn + 7-level dendrite)
  ├─ локально модулированная химия
  └─ source/time tagged spike events ─┐
                                     ├─ один recurrent mesh → vec[time, 256] → decoder → token
REC (SON-based observer + нужные feedback state) ─┘                 └─ token/context → следующий REC/zone tick
```

У этой схемы один владелец каждого состояния, один recurrent integration space и один output decoder. Существующие inter-column и Bio-RWKV пути либо становятся частью этой recurrence, либо остаются за пределами генерации; параллельные аналоги с тем же входом/выходом не сохраняются ради числа модулей.

### 43.2 Что подтверждено, что остаётся гипотезой

* **Подтверждено кодом:** MoE top-k выбирает зоны; колонка получает predecessor feedback; local/global chemistry доходит до клеточных механизмов; Bio-RWKV делает apical bias; SON state обновляется после выбора output; GW broadcast/AST routing bias входят в следующий organism tick; четыре token-score компонента суммируются.
* **Подтверждён структурный разрыв:** из 16 созданных inter-column connectors только predecessor 8 находятся на живом `step()` lookup; вторые `i→i+2` edges не вызываются этим путём.
* **Подтверждён недействующий контракт:** `DiscretePredictiveCodingBarrier` объявляет `PROBE`/hard wall, но action mode сам по себе не вызывает отдельное зондирование; фактический потребитель бинарного pin — Bio-RWKV.
* **Подтверждены отсутствующие consumers:** VolumeTransmission H2S не имеет live cortical consumer; `DualHippocampus.fast_context()` не имеет вызова в репозитории; `dht_exact_vec` не передаётся MoE caller'ом Bio-RWKV.
* **Не доказано измерениями:** что lag router, действующий inter-column ring, Bio-RWKV, REC, Pool-C token votes или chemistry path policy улучшают полезную свободную генерацию. Наличие обновления, вызова или argmax-переключения не закрывает этот вопрос.

### 43.3 Решение против «модулей ради модулей»

Перед переносом в mesh для каждого контура должен быть указан ровно один из статусов: **локальная зона**, **mesh-рёбра/динамика**, **REC**, **fast-memory cue**, **выходной decoder**, **наблюдаемая телеметрия**, **вывод из live path**. Два модуля с одним owner state, одним входом, одинаковой recurrence и одинаковым выходом сводятся к одному пути. Если переносимый модуль не имеет уникального потребителя или меняет только старый logit score, его интерфейс в новую генерацию не сохраняется.

Это классификация для проектирования, не удаление кода. P2 начинается после закрытия оставшейся карты: точная topology всех inter-column edges, zone-specific receptor/actuator mapping и конкретный CA3/episode-to-cue payload. Runtime-код не изменён; тесты и прогоны не запускались.

### 43.4 Фактический маршрут токена в текущем дереве

Ниже зафиксирован основной маршрут `ngrams_OFF` (таков default в `flat.py`), который реально нужно заменить/пересобрать. Это несколько слоёв управления и подсчёта кандидатов, а не единый текущий спайковый decoder.

```mermaid
flowchart LR
    P[Промпт и prefix] --> Q[Синтаксический query / CA3 poles]
    Q --> T[TDR shortlist]
    Q --> H[DualHippocampus recall]
    H --> T
    T --> I[Токенный input vector]
    I --> D[IntegratedOrganism full tick; adaptive tick count]
    D --> M[MoE top-k zones]
    M --> C[CorticalColumn + 7-level dendrite]
    C --> S[Weighted pooled spikes + L5]
    S --> L[SpikingLanguageLoop projector scores]
    Q --> R[Dendritic readout scores]
    Q --> PC[PC candidate scores]
    H --> EV[Episodic token votes / Pool C]
    L --> X[Candidate score fusion]
    R --> X
    PC --> X
    EV --> X
    X --> B[BA44 post-score modulation / chemistry EOS offset]
    B --> Y[Token selection]
    Y --> Z[SON reflection, pointer injection, boundary stop]
    Z --> P
```

* `flat.py:_language_token_distribution()` строит shortlist и candidate-aligned evidence. В `ngrams_OFF` основной путь тоже вызывает этот распределитель; «OFF» означает отключённые n-gram, а не одиночный SNN-голос.
* `ngrams_ON` — ещё один маршрут: `_synthesize_single_beam_from_weights_only()` начинает с dendritic scores, добавляет n-gram conductances, spiking projector и PC candidate scores, затем применяет BA44 candidate modulation. Это не тот же scoring path с одной дополнительной функцией, а параллельная реализация набора кандидатов. При переходе на mesh обе ветви должны сходиться в один decoder-контракт; включённые n-gram не становятся частью новой целевой схемы автоматически.
* После миграции P1.2 `present_fast()` выполняет один полный `IntegratedOrganism.tick()`, а `present()` повторяет тот же tick по адаптивному dwell-бюджету. Путь генерации больше не переключает набор активных модулей в зависимости от уверенности; меняется только число полных тиков.
* В полном dwell множество экспертов после первого тика фиксируется (`route_lock`), а spikes/L5 усредняются до возврата из `present()`. Идентичность источника и временная последовательность зоны поэтому теряются до `SpikingLanguageLoop`; target mesh должен получать frames до этого слияния.
* MoE передаёт предыдущий column raster через фактически используемый predecessor connector; затем выдаёт gated sum текущих колонковых spikes и L5. Bio-RWKV обновляется после текущих `column.step()` и сдвигает апикальный потенциал активных зон для последующей динамики — это рекуррентная обратная связь с задержкой, не токенный score текущего тика.
* `SpikingLanguageLoop` усредняет pooled spikes и L5 и применяет `w_projector` к допустимым token IDs. Он сейчас не декодирует временной популяционный raster целиком.
* Затем текущий маршрут суммирует `readout`, `spiking`, `pc`, `episodic`; BA44 может изменить итоговые candidate scores, chemistry может добавить EOS offset. `TokenCandidateIndex` заранее ограничивает множество кандидатов.
* После выбора токена SON получает уже выбранный token embedding. В некоторых путях он участвует в sentence-stop; pointer map может подставить заранее связанные token IDs; BA44 perspective transform меняет траекторию. Это выходные пост-операции, не события mesh.
* Beam-path дополнительно экспортирует/восстанавливает динамическое состояние на ветвь и отбирает завершённую траекторию через SON VTE. Semantic closure/grounding в текущем neural path сохраняется как диагностика кандидата; по найденному selection path это не gate допуска.

### 43.5 Оболочка приложения и явные маршруты в обход организма

`ziwago_assistant.chat()` — app dispatcher, а не эквивалент `organism.generate()`. Он классифицирует запрос и может ответить без входа в основной beam: запись имени, запись явного утверждения, history recall, counterfactual simulation и graph-isomorphism response имеют собственные ранние возвраты (`ziwago_assistant.py:178-316`). Эти маршруты не считать голосами mesh и не смешивать с измерением полезности нейронной генерации. Их можно оставить как внешние продуктовые команды, если результат помечен `generation_route` и тестирование core идёт напрямую через организм.

`chat_with_document()` — отдельный extractive/open-book продуктовый контракт с source spans. Его отказ при отсутствии извлечённых фрагментов не является поведением языкового mesh. `_finalize()` в обычном `chat()` добавляет grounding report с `enforced=false`; это пассивная телеметрия. Отдельный `evaluate_semantic_pole_closure_and_grounding()` также не подменяет выбор beam на текущем пути, несмотря на строгую формулировку docstring.

В целевом ядре это даёт четыре правила границы:

1. **Core generation test** вызывает организм напрямую, фиксирует маршрут/декодер и исключает ранние app returns.
2. **Командные действия** (имя, обучение по явному указанию, document extraction, графовая операция) остаются именованными app-инструментами, а не маскируются под сгенерированный mesh-токен.
3. **Любое пост-декодерное изменение** (token pointer injection, perspective rewrite, punctuation stop) либо превращается во вход/состояние до mesh и обучается там, либо остаётся отдельным явно названным приложением; его нельзя засчитывать как решение SNN.
4. **Никакого скрытого grounding-вмешательства** в обычный генерационный токен: passive verifier остаётся только наблюдателем, а документный source gate относится лишь к задаче, которая сама требует ответа по документу.

### 43.6 Решение о сохранении функций, а не объектов

| Единственная целевая ответственность | Текущий источник функции | Решение, исключающее дублирование |
|---|---|---|
| Владелец времени и `C_g/C_z` | `OrganismPhysiology` / `IntegratedOrganism` | Сохранить одного владельца. Не создавать отдельный химический clock/state в mesh. Передавать неизменяемый snapshot одного tick. |
| Рекрутирование зон и локальная интеграция | MoE router → `CorticalColumn` → 7-level dendrite | Сохранить как локальные зоны; MoE определяет участие. Выдать события каждой зоны до weighted sum. Не оставлять ещё один surface expert, который независимо голосует за токен. |
| Межзонная рекуррентность | Predecessor connectors + lag router + Bio-RWKV | Свести полезную межзонную recurrence к одному владельцу mesh state. Существующие веса/статистики — только инициализационные кандидаты после проверки соответствия топологии; необслуживаемые рёбра и параллельный scalar apical broadcast автоматически не переносить. |
| REC/рефлексия | `SONReflectiveColumn` и подходящие GW/Meta/AST state | В целевом смысле REC — наблюдающая популяция/подсостояние той же mesh-рекурсии. Не держать отдельно SON recurrence плюс второй REC recurrence. Входы: input, предыдущий output, mesh state, `C_g`; выход: spike events в общий mesh. |
| Fast memory | `DualHippocampus` / CA3 retrieval | Сохранить один эпизодический owner; retrieval ID/score/payload преобразуются в cue для зоны/mesh. TDR остаётся адресатором/индексом вычисления, не вторым memory owner и не жёстким decoder whitelist. |
| Генерация token | Текущая смесь dendritic, spiking, PC и episodic scores | Ввести один decoder mesh event sequence. Существующие головы можно использовать как teacher/инициализацию/диагностику только при заданном уникальном интерфейсе обучения; на inference они не суммируются как независимые решения. |
| Медленное обучение и сон | SWS, SWR, slow reservoir, REM dreamer | Оставить вне per-token mesh transition: они меняют долговременные параметры/память между эпизодами. Внутри токенного шага — только текущие химические и краткосрочные mesh states; не делать второй «сонный декодер». |
| App-level специализация | `ziwago_assistant.chat()` и document QA | Сохранить как явные внешние операции с маркировкой маршрута. Не включать их результаты в метрики нейронного decoder и не переносить внешние шаблоны в mesh как скрытые правила. |

Итоговое ограничение проекта: объект переносится только тогда, когда он владеет уникальным состоянием или даёт уникальную преобразуемую функцию в назначенной зоне. Если его работа уже покрывается тем же owner/state/path, переносится максимум полезный сигнал или параметр, а не второй объект с тем же поведением. До P2 остаются обязательными: полная edge topology, матрица receptor→zone actuators, точный episode payload→cue контракт, обучение temporal decoder и решение, какие app routes находятся вне области SNN.

Это дополнение — инвентаризация и проектная граница. Оно не меняет runtime-код, веса и checkpoint; тесты/обучение не запускались.

## 44. Переход P1.1 — сквозной контракт zonal events + chemistry (26.11.2026)

Первый кодовый срез сохраняет вход mesh без добавления второго recurrent-модуля и без изменения решения текущего decoder.

* `SparselyGatedCorticalMoE.step()` теперь возвращает `ZoneEventFrame` для каждого owner tick: raster хранится отдельно по всем зонам, inactive зоны представлены нулём, active IDs и gate participation сохранены отдельно. Спайки не умножаются на gate и не сливаются в weighted sum до выхода из producer.
* `MeshChemicalSnapshot` несёт тот же `tick_id` и `phase`, global scalar actuator state и локальную матрицу `[zone, 3] = [ATP, ADO, load]`. В `IntegratedOrganism.present()` frames всех dwell-ticks собираются в упорядоченную последовательность; `present_fast()` выдаёт один frame с тем же контрактом. `zone_load` прокинут от владельца физиологии через оба production пути.
* Существующие `combined_spikes`, `combined_l5_drive` и `SpikingLanguageLoop` пока сохранены для текущего декодера. Это временная совместимость во время перехода; новый mesh и дополнительный token-score не добавлены, поэтому результаты генерации от этого среза не должны измениться по замыслу.
* Frames — значения возвращаемого результата одного вызова, не новое persistent runtime state; в checkpoint/snapshot ничего не добавлялось, миграция восстановления на этом срезе не требуется.

Следующий срез должен назначить единственного владельца межзонного recurrent state и подключить его к этим frames и chemistry snapshot. Только после этого следует переводить `SpikingLanguageLoop` на temporal mesh output и отключать candidate score fusion; параллельный второй recurrence или ещё один token head не добавлять. Runtime-поведение не прогонялось тестами или обучением в этом шаге.

## 45. Переход P1.2 — один полный organism path на генерации (26.11.2026)

Убран выбор между неполным fast-контуром и полным organism-контуром на основании уверенности:

* `IntegratedOrganism.present_fast()` теперь вызывает один `tick()` полного организма с пластичностью закрытой. Сохраняются action, TRN/thalamus, hippocampus, limbic, workspace/meta-control, chemistry и MoE. «Fast» обозначает бюджет в один тик.
* В `flat.py:_language_token_components()` каждый токенный кандидат проходит через `life.present()`. Entropy/DA/ATP определяют число полных тиков; открытый синтаксический кадр сохраняет минимум два тика. Уверенный токен может получить один полный тик.
* Запросные CA3-полюса в `_prepare_language_sequence(fast=True)` также используют один полный tick. Различие с многошаговым режимом теперь только во времени/числе тиков, не в наборе активных модулей.
* Поля owner state и checkpoint не добавлялись; изменение затрагивает только маршрут вызова. `GreatMapping` §43.4 описывает актуальную единую схему, а §44 фиксирует предшествующий P1.1 срез.

Это меняет стоимость обычной генерации: fast tick теперь включает ранее пропускавшиеся контуры. Латентность не измерена; следующий performance шаг должен сокращать лишние копии/обновления внутри одного пути, сохраняя его участники. Тесты, обучение и генерационные прогоны в этом шаге не выполнялись.

## 46. Аудит активной межзонной recurrence перед P1.3 (26.11.2026)

Проверена фактическая горячая цепочка `SparselyGatedCorticalMoE.step()`; ниже разделены локальная динамика зоны, межзонная передача и control-маршрутизация. В `ZoneEventFrame` добавлена однотиковая `recurrent_telemetry`: реально читаемые edge IDs, нормы connector/workspace drive и норма/апикальное действие Bio-RWKV. Это диагностика существующих потоков, не новый mesh и не persistent state.

| Путь | Реальный producer → consumer | Функция и статус |
|---|---|---|
| Локальная recurrence | `CorticalColumn.w_rec` → та же колонка в `column.step()` | Внутренняя динамика зоны. Не является вторым межзонным mesh и не должна удаляться вместе с межзонными связями. |
| Межзонный spike feedback | `columns[pred_src]._last_s` → `inter_column_32x32[(pred_src,cid)].forward()` → `x_fb_32` → активная колонка | Реальный источник межзонного рекуррентного сигнала; STDP обновляется после шага зоны. Теперь все зоны читают один snapshot предыдущего тика и STDP использует тот же pre-event независимо от порядка active IDs. В горячем пути `pred_src=(cid-1) mod n_columns`, поэтому читается кольцевое ребро predecessor→target. Хотя конструктор создаёт также рёбра `(i,(i+2) mod n_columns)`, lookup в `step()` их не запрашивает: эти дополнительные объекты сейчас не участвуют в forward/learning пути, хотя остаются в памяти и обходе состояния. |
| Макроконтекст Bio-RWKV | `x_in[0]` + prediction error + NE → `bio_rwkv.step()` → `mean(apical_context_vec)` → одинаковый скалярный сдвиг `v_a` всех активных колонок | Второй независимый recurrent owner. Он не передаёт зональный spike pattern в mesh: высокоразмерный context сводится к одному скаляру перед апикальным потенциалом. Его веса локально обучаются. Это активная связь, но её роль как отдельного второго recurrence должна быть пересмотрена при выборе единственного mesh state owner. |
| Lag router | Предыдущие `col_rates` → `lag_plv_router.step_phases_and_compute_causal_matrix()` → route scores/top-k | История активности меняет выбор зон, но causal matrix не подаётся как spike pattern в соседнюю зону. Это control/routing state, а не ещё один event-flow edge. |
| Зональная/общая химия | `OrganismPhysiology` → `zone_atp`, `zone_ado`, `zone_load` + global `modulator_bundle` → локальный `_mod_ctx` колонок | Зонально различаются ATP/ADO (через `lambda_atp`, `a1_gain`), а `p_release`/прочие bundle-поля общие. `MeshChemicalSnapshot` сохраняет эти значения для диагностики, но production mesh, который связывает локальную химию с пересборкой межзонального spike pattern, пока не реализован. |

### Решение по владению перед следующим срезом

1. Единственный активный источник **межзонного spike feedback** сейчас — predecessor connector ring. Локальные recurrent synapses остаются собственностью каждой зоны.
2. `Bio-RWKV` — не эквивалент connector ring: он обрабатывает входной вектор целиком и broadcast-ит scalar в апикальные потенциалы. Поэтому нельзя объявлять его «уже готовым mesh» или просто оборачивать оба пути новым классом.
3. До переноса проверить snapshot/restore для обоих владельцев и определить судьбу неиспользуемых двухшаговых connector objects. Не удалять эти поля до проверки старых restore snapshots и фиксации миграции.
4. Следующий архитектурный срез P1.4 должен назначить одного владельца **межзонного temporal state**, подавать ему zonal event frames и химический snapshot с тем же `tick_id`, а его результат направлять в один downstream spike-pattern interface. Проверка обязательна на двух соседних ticks и при разном local chemistry; пока этот срез и его измерения не выполнены.

Межзонный update теперь использует синхронную семантику: ни вычисление feedback, ни локальный STDP не зависят от того, в каком порядке router перечислил активные зоны. Это source-level исправление; его runtime эффект ещё не проверен.

Этим срезом зафиксированы source-level wiring и инструментирование каждого события. Фактические значения телеметрии появятся только при следующем runtime probe; runtime, тесты и обучение в рамках §46 не запускались.

## 47. Restore-контракт recurrent-механизмов (26.11.2026)

Перед сменой владельца recurrence проверены два разных формата состояния:

* Полный `SparselyGatedCorticalMoE.export_state_dict()` сериализует object tree целиком. Поэтому туда попадают веса и состояние `bio_rwkv`, а также все объекты `inter_column_32x32`, включая неиспользуемые второй-hop keys. `load_runtime_tree()` восстанавливает поля checkpoint и по умолчанию сохраняет новые поля живого объекта, которых в снимке ещё нет.
* Beam/dynamic snapshot уже разрезан: `_dynamic_state_paths()` сохраняет temporal state Bio-RWKV (`num_state`, `den_state`, `current_macro_context`, flush/arbiter counters), но для connector objects сохраняет только динамическую телеметрию (`last_flop_efficiency`, active tiles, execution mode). Веса connectors принадлежат общей модели, не ветви beam.
* Следовательно, новый persistent `SynapticMesh` потребует явной restore migration: создать/инициализировать его состояние при загрузке старого checkpoint и записать результат в `restore_migrations`. Старые Bio-RWKV state и connector weights нельзя молча считать перенесёнными, если новая топология не имеет точного отображения.
* Исполняемые классы и second-hop connector layout присутствуют в read-only `Ziwago18original/neuroweave10/cortex/moe_cortex.py`. Ничего из них не удалено в текущем рабочем дереве; перед удалением legacy keys потребуется отдельная запись migration manifest и фильтрация старых full/dynamic snapshots.

Это статическое чтение сериализатора и restore hook (`moe_cortex.py`, `flat.py:4123+`); фактическую миграцию старого checkpoint и её отчёт здесь не проверяли.

## 48. Decoder boundary: где теряются зона и время (26.11.2026)

После среза P1.4a `SpikingLanguageLoop.cortical_features()` читает `ZoneEventFrame.mesh_activity`, сохраняет порядок тиков и адаптивно сводит временную ось к четырём bins. Каждый bin — популяция, затем обучаемый `512 → 128` temporal encoder даёт `512` decoder-признаков (`4 × 128`). L5 больше не входит в спайковый decoder. Локальная CE обновляет encoder и token projector независимо от readout/PC auxiliary logits; population credit также обучает разрежённые зонально-популяционные связи mesh через eligibility trace. Старый размер `683` не является контрактом новой версии.

Текущий интерфейс перехода:

1. `SparselyGatedCorticalMoE.step()` передаёт в mesh zonal events и chemistry snapshot с тем же `tick_id`; несовпадение тиков и форм проверяется внутри mesh.
2. Mesh выдаёт **один** population pattern и recurrent state. `SpikingLanguageLoop` читает последовательность этих паттернов по dwell ticks как единственный источник спайкового decoder.
3. Decoder использует temporal encoder `512 → 128` и 4 bins; обучения projector через внешние readout/PC logits больше нет. Локальная CE также передаёт population credit к eligibility в mesh.
4. Переход уже активен в коде, но attribution/полезность не подтверждены runtime-числами. Прежнее pooled spike summation больше не подаётся в spiking decoder.

Runtime generation и обучение новой mesh-архитектуры ещё не запускались; это следующий этап после завершения структурной перестройки.

### Текущий статус P1

| Срез | Состояние | Доказательство / ограничение |
|---|---|---|
| P1.1 — source/time-preserving zone events + chemical snapshot | Wired | `MoECortexOut.zone_event_frames` собираются по ticks в `IntegratedOrganism.present()` и теперь подаются в mesh/temporal decoder. |
| P1.2 — один полный набор organism subsystems | Wired | `present_fast()` = один полный tick; adaptive dwell повторяет тот же путь. Latency после выравнивания не измерена. |
| P1.3 — синхронный predecessor state + recurrent telemetry | Код изменён | Все active zones и STDP читают предыдущий tick; значения telemetry пока не сняты runtime probe. |
| P1.4a — competitive recurrent mesh → temporal decoder | Код подключён | `combined_spikes` теперь mesh population activity; decoder читает tick-preserving frames и обучается по mesh-only CE. SWS укрепляет/прореживает mesh-рёбра, REM может добавлять рёбра из old→fresh episode traces. Runtime-полезность и динамика обученных связей ещё не измерены. |
| P1.4b — единый production token boundary | Код подключён | Readout, BA44, CA3, episodic retrieval и TDR переводятся во входное состояние до mesh; production выбирает токен одним temporal mesh decoder по всему его обученному словарю. Runtime-поведение ещё не измерено. |

## 49. Обучение и inference сейчас делят несколько token heads (26.11.2026)

Проверена пара `_language_token_components()` → `_language_token_distribution()` → `train_wave_with_neuromodulator_reward()`:

* Production-генерация больше не складывает token heads: единственные logits выдаёт mesh decoder. Readout, BA44, CA3, episodic memory и TDR дают контекст до mesh; PC и learned pathway-gain политика исключены из language token output.
* `SpikingLanguageLoop.learn()` теперь обучается на собственном временном mesh-паттерне без `readout + pc` в auxiliary logits. Другие локальные обучающие контуры пока сохраняются, но их выходы не должны оставаться независимыми token voices в целевой версии.
* Старые 683D probes, тестовые контракты и обученные чекпоинты относятся к прежней архитектуре и не ограничивают новую. Для новой версии нужен новый цикл обучения; старые веса не мигрируются автоматически.

### Порядок P1.4 без второго решения токена

1. Перенести dendritic/readout, episodic memory, BA44 и контекст из независимых token-logit голосов во входы зон, mesh-state или decoder context; сохранить один выбор токена после mesh.
2. Пересобрать objective совместного обучения вокруг mesh trajectory и одного decoder. Локальные правила зон и DA-модуляция должны получать атрибутируемый credit от этого выхода.
3. Сформировать чистую новую версию без автоматической миграции старых `w_projector` и fusion weights. Старые тесты можно оставить как архивные измерения, но они не являются acceptance новой архитектуры.
4. После перестройки запустить целевое обучение и проверять полезные диалоги, спайковую активность, память и поведение после сна; кодовая трассировка сама по себе не доказывает качество.

## 50. P1.4a: зональные события сходятся в рекуррентный mesh (26.11.2026)

`SparselyGatedCorticalMoE` теперь владеет `CorticalSynapticMesh`. Каждый тик передаёт ему полный `spikes_by_zone [zones, batch, population]`, router participation и синхронный `MeshChemicalSnapshot`. В каждой зоне фиксирована разрежённая топология: на источник приходится 4 выхода в общее population-пространство; их веса обучаются по eligibility и decoder credit, а сумма выходных весов нормируется по источнику. Mesh переносит зональные spike-события через эти проекции, применяет локальный gate `ATP / (1 + (ADO / 0.35)²)` и общий release gain из `p_release`, затем выбирает strongest qualified event по зонам. Это конкуренция преобразованных событий, а не сумма expert activity. Отдельная разрежённая популяционная рекуррентность распространяет предыдущее состояние по mesh-рёбрам и смешивает его с текущей активностью; retention модулируется ACh. Локальный `zone_load` сохраняется в snapshot и telemetry, но пока не влияет на передачу из-за отсутствия нормированного контракта единиц.

Новый mesh включён в существующий фазовый контракт сна: `consolidate_sws()` усиливает веса по eligibility и удаляет рёбра ниже относительного порога, сохраняя сильнейшее ребро каждого источника; `sprout_rem_links()` получает старые и свежие cortical traces и может заполнить нулевые слоты зональной или рекуррентной топологии. SWS не создаёт рёбра, REM не выполняет pruning. Отдельная telemetry сообщает active/pruned/sprouted edges по каждому пути.

Путь токена в спайковом decoder теперь сохраняет последовательность `mesh_activity` по dwell ticks, ресэмплирует время в 4 bins и преобразует каждую популяцию через обучаемый `512 × 128` encoder. Итоговый decoder получает `512` temporal features. При обучении token CE обновляет temporal encoder и projector; population credit распространяется обратно к зональным и рекуррентным mesh-связям через локальные eligibility traces, а DA модулирует скорость их обновления. Decoder не читает L5 и не получает readout/PC auxiliary logits.

В `MoECortexOut.combined_spikes` теперь лежит выход mesh. `combined_l5_drive` остаётся для других активных системных потребителей (feedback, PC/readout), но не является вторым блоком спайкового decoder. `ZoneEventFrame` хранит исходные zonal events, local/global chemistry, mesh activity, победителя конкуренции и telemetry. Полный snapshot сохраняет топологию и обученные mesh connection weights; динамический branch snapshot сохраняет population state и eligibility, не копируя обучаемые веса.

Языковой state маркируется `architecture_id = mesh-contextual-v2`. Полный restore предварительно проверяет его до изменения живых весов; state предыдущей схемы явно отклоняется вместо частичной или молчаливой миграции. Новая версия требует нового обучения.

**Граница среза на момент §50:** здесь описана связка mesh producer + самостоятельный temporal decoder. Следующий раздел фиксирует завершённый перенос production token boundary и заменяет оценку «standalone» на актуальный контекстный маршрут. Качество новой архитектуры не измерено.

## 51. P1.4b: единый контекстный вход и единственный mesh decoder (26.11.2026)

`_language_token_distribution()` теперь выдаёт полный обученный словарь `SpikingLanguageLoop.token_ids`. TDR shortlist выбирает только bounded набор колонок для предшествующего mesh readout-cue; он превращён в разрежённый адресный контекст с rank-support весами, а telemetry явно помечает `role=mesh_context_address` и `decoder_whitelist=false`. Temporal mesh получает полный словарь независимо от этого контекстного набора, поэтому правильное слово не может быть исключено shortlist-ом.

До `life.present()` собирается единый 64D входной state: запрос с BA44 syntax context, последний токен префикса, top-16 взвешенная VSA-свёртка dendritic readout logits, episodic token evidence, TDR address context и confidence-weighted CA3 cue. Каждый источник нормируется и входит в один суперпозиционный вектор; далее обычная физиологическая цепь рекрутирует cortical zones, передаёт zonal spikes и отдельные химические snapshot в `CorticalSynapticMesh`, а temporal decoder преобразует mesh population trajectory в token logits.

После mesh нет добавления независимых `readout`/`PC`/episodic логитов, BA44 candidate bias или chemistry EOS offset. Химия влияет внутри зон/mesh и на TDR compute/context budget; старое additive chemistry-path policy отключено и удалено из language training scope. PC больше не обучается как отдельная токенная голова. `pathway_credit.learn_response_credit()` возвращает `retired_single_mesh_decoder` и не обновляет веса старой политики.

Дорогой дендритный readout вычисляется на TDR-адресованном подмножестве, когда TDR включён; это подмножество питает только 64D cue. Temporal mesh decoder независимо оценивает полный `SpikingLanguageLoop.token_ids`. Его локальный CE также обязан использовать полный mesh vocabulary; `readout.col_to_tok` остаётся контекстным банком, не маской токенов-целей. `teacher_forced_likelihood()` по умолчанию использует тот же TDR context route, что production; `use_tdr=False` оставлен для явной абляции. Отдельная telemetry считает, попадал ли gold token в TDR address shortlist; этот показатель диагностирует память и не ограничивает decoder. P2 подтвердил проводку, а один P3 train-пример — локальные изменения весов и небольшое улучшение teacher-forced NLL на той же паре. Полезная генерация и перенос на не обучавшийся пример ещё не подтверждены.

## 52. P2 probe нового mesh-контурa без checkpoint (26.11.2026)

Для проверки именно проводки создан `tools/probes/mesh_contextual_v2_p2_trace.py`. Он построил новый организм без восстановления, временно зарегистрировал полный tokenizer vocabulary в temporal decoder с необученными весами и прошёл три token-step: два разных входа и повтор первого из идентичного evaluation snapshot. Запуск шёл через `tools/limited_run.py`.

| Наблюдение | Результат | Источник |
|---|---:|---|
| Decoder vocabulary | 50 257, необученный bootstrap | `runs/mesh_contextual_v2_p2_trace_20261126.json:decoder_vocab_size`, `decoder_vocab_is_trained` |
| Вход A: token-step spikes / temporal feature norm | 2 734 / 1.0 | `rows[0].spike_count_window`, `rows[0].temporal_features.l2` |
| Вход B: token-step spikes / temporal feature norm | 1 906 / 1.0 | `rows[1].spike_count_window`, `rows[1].temporal_features.l2` |
| Межвходовая mesh cosine | 0.8968403; L2 delta 7.209537 | `prompt_pair_comparison.cross_input_pattern_cosine`, `cross_input_pattern_l2_delta` |
| Повтор идентичного входа | cosine 1.0; L2 delta 0 | `prompt_pair_comparison.same_input_replay_cosine`, `repeat_pattern_l2_delta` |
| Пик памяти процесса | 4.66 GB при лимите 5.82 GB | `runs/mesh_contextual_v2_p2_trace_20261126.log` |

Вывод ограничен: путь детерминирован и меняет mesh pattern при смене входа, однако высокая cross-input similarity требует дальнейшей проверки амплитуды контекстного влияния. В некоторых dwell ticks raster источников нулевой, но mesh activity сохраняется через рекуррентный state; это кандидат на локальный разбор credit в P3. Top-5 случайного untrained decoder не является генерацией и в оценке качества не используется.

Первый запуск этого probe поймал TDR-ошибку: `TokenCandidateIndex.propose()` читал `rank_weight` в отчёте, хотя список был создан только внутри ветви усечения. Инициализация рангов перенесена до ветвления; повторный ограниченный probe завершился. Это исправление закрывает малый-pool путь, ранее не покрытый текущими полными-vocabulary сценариями.

## 53. P3: локальное обучение mesh и decoder (26.11.2026)

Кодовая трассировка показала рассогласование обучения и инференса: production decoder оценивал полный `SpikingLanguageLoop.token_ids`, но локальный `learn()` получал `readout.col_to_tok`. На свежем организме readout намеренно узок, поэтому он превращался бы в скрытый output shortlist. Исправлено в `ziwago/organism/flat.py`: при обучении `spiking` SLL сначала инициализирует полный словарь токенизатора и получает его же как CE-кандидаты; dendritic readout остаётся малым контекстным банком. Та же инспекция обнаружила несуществующий `pc_loss` в отчёте mesh-only обучения. Поле теперь явно `None`, поскольку PC снят с единого token path. Интегрированный train-report также считает пары и токены независимо от наличия `life`.

Проба `tools/probes/mesh_contextual_v2_p3_local_train.py` создала организм без checkpoint и обучила только `spiking` на одной короткой паре из локального Dolly-15k. Перед/после измерение выполнено через `teacher_forced_likelihood(use_tdr=False)` на той же паре; текст пары в JSON не копируется, вместо него записан SHA-256. Строгая повторная оценка с одним отдельным примером и без readout/TDR/BA44/hippocampus записана в §54; именно она используется для вывода о переносе.

| Наблюдение | Значение | Источник |
|---|---:|---|
| Полный mesh decoder / контекстный readout | 50 257 / 25 токенов | `runs/mesh_contextual_v2_p3_local_train_20261126.json:vocabularies` |
| Обучающий пример | Dolly-15k, строка 3, 10 prompt BPE, 24 response BPE | `...json:source` |
| Teacher-forced mean NLL, до → после | 10.8248 → 10.6855 nats/token (−0.1393) | `...json:before.mean_nll`, `after.mean_nll` |
| Top-1 / top-5 на той же паре, после | 1/24 / 2/24 | `...json:after.top1_accuracy`, `top_k_accuracy` |
| Целевые обновления / ненулевые признаки / спайки | 25 / 25 / 25 | `...json:training.spiking_token_updates`, `spiking_feature_nonzero_tokens`, `spiking_neural_spike_tokens` |
| Изменение SLL target columns / temporal encoder | 0.97296 / 0.004750 L2 | `...json:weight_changes` |
| Изменение zonal / recurrent mesh weights | 0.0001537 / 0.00006830 L2 | `...json:weight_changes` |
| Пик процесса | 4.96 GB при hard cap 6.40 GB; скрипт 98.0 s, train wave 67.0 s | `runs/mesh_contextual_v2_p3_local_train_retry_20261126.log`, `...json:elapsed_seconds`, `training.elapsed_sec` |

Интерпретация ограничена одной обученной парой: снижение NLL и ненулевые изменения подтверждают, что локальное правило передаёт сигнал от mesh до projector/encoder/синапсов; это не доказательство полезного ответа, переноса или обобщения. Первый запуск после реальных обновлений упал на `NameError: pc_loss`; в повторном запуске поле было исправлено. Успешный JSON создан до последующей починки счётчиков `tokens_trained`/`throughput_tok_per_sec`, поэтому именно эти два поля в сохранённом результате показывают нули и не используются как измерение. Повтор ради пересчёта не запускался; в коде счётчики теперь учитывают integrated `life` path.

## 54. P3 transfer: один held-out пример после локального обновления (26.11.2026)

Для проверки переноса запущен один новый организм с тем же seed и одной train-парой (Dolly-15k, строка 3); отдельная строка 4 использовалась только для оценки до/после. Чтобы её response-токены не попадали в контекстный банк, метрика считала NLL непосредственно по полному mesh decoder и временно отключала readout, TDR, BA44 и hippocampus. Обучение шло штатным `spiking` маршрутом; никаких checkpoint не загружалось и не сохранялось.

| Наблюдение | Значение | Источник |
|---|---:|---|
| Словарь decoder | 50 257 токенов; readout в eval аблирован | `runs/mesh_contextual_v2_p3_transfer_meshonly_20261126.json:vocabularies`, `heldout_before/after.evaluation_route` |
| Train-пара, mean NLL / top-1 / top-5 | 10.824887 → 10.679089; 1/24; 4/24 | `...json:train_before`, `train_after` |
| Held-out строка 4, response | 8 BPE-токенов | `...json:heldout_pair.response_token_count` |
| Held-out mean NLL | 10.824819 → 10.791296 nats/token (−0.033523) | `...json:heldout_before.mean_nll`, `heldout_after.mean_nll` |
| Held-out правильные top-1 / top-5 | 0/8 / 0/8 до и после | `...json:heldout_before/after.top1_accuracy`, `top_k_accuracy` |
| Обновления / ненулевые признаки / спайки | 25 / 25 / 25; mesh update norm sum 0.000872 | `...json:training` |
| Реальный train telemetry | 1 пара, 34 prompt+response BPE, 0.6 токена/с | `...json:training.pairs`, `tokens_trained`, `throughput_tok_per_sec` |
| Время и пик памяти | 88.319 s; 4.96 GB при hard cap 6.00 GB | `...json:elapsed_seconds`, `runs/mesh_contextual_v2_p3_transfer_meshonly_20261126.log` |

Результат: градиент/локальный credit живы и дают заметное подстраивание на train-паре; на отдельной короткой паре есть только малый NLL-сдвиг без единого правильного токена в top-5. Это слабый transfer-сигнал, не полезная генерация и не подтверждение обобщения. Следующий шаг — анализ token-rank трасс на этих двух парах и контекстная абляция readout/TDR на неизменном префиксе, прежде чем наращивать обучение.

## 55. P1 audit: `chat()` до mesh token и устранение обходов (26.11.2026)

Обычный текстовый запрос статически проходит `ZiwagoBiologicalSNNAssistant.chat()` → `ZiwagoOrganism.generate_response()` → `pure_neural_generate_response()` → `_synthesize_neural_beam_search()` → `_language_token_distribution()` → `SpikingLanguageLoop` decoder. Для production внутри `pure_neural_generate_response()` `ngrams_enabled` жёстко false; `generate_response()` явно сообщает `fallback_used=false`. `_finalize()` запускает grounding только как passive diagnostic (`enforced=false`); он не переписывает текст и не запрещает ответ. При обычной единственной mesh-кандидатуре SON/VTE получает один candidate, значит не может заменить её другой траекторией.

Инспекция выявила три реальные точки обхода единого mesh-пути и исправила их в `ziwago/organism/flat.py`:

| Было | Теперь | Обоснование |
|---|---|---|
| При нескольких CA3 clause poles выполнялся `_synthesize_single_beam_from_weights_only()` отдельно по каждому полюсу, затем `bridge_two_attractor_clauses_in_ba44()` собирал строку | Несколько полюсов нормируются и сворачиваются в единый contextual cue; дальше работает один mesh decoder | Контур выбора не должен порождать независимые поверхностные фрагменты и сшивать их после токена |
| Arcuate pointer заменял канонический head-token на сырые filler BPE IDs и пропускал остаток canonical span | Обычный mesh-путь не строит и не передаёт output pointer map; bindings участвуют в query/CA3 context, каждый выходной ID выбирает mesh decoder | Fast memory становится входом зоны, а не вторым моторным декодером |
| BA44/TPJ perspective shift переписывал часть уже сгенерированных местоимений | Mesh-выход не мутируется после декодирования; синтаксический контекст BA44 по-прежнему читается внутри каждого token step | Перспектива должна менять состояние/контекст до токена, не заменять токен постобработкой |
| Продолжение связанного эпизода использовало `_synthesize_single_beam_from_weights_only()` и дополнительно правила пробела/текста | Если запрашивается цепочка эпизодов, continuation снова проходит mesh decoder с предыдущим текстом как внутренним префиксом и вторым полюсом как cue; общий `max_tokens` соблюдается | Один decoder сохраняется во всей ответной последовательности |

Отдельные режимы остаются явно помеченными dispatch-путями, а не молчаливыми постфильтрами: ввод собственного имени записывается как пользовательский факт; история может возвращаться из истории; counterfactual/analogy могут отвечать специализированным модулем; `chat_with_document()` остаётся отдельным extractive документным режимом. Они не выдаются за обычную mesh-генерацию и видны через `generation_route`. Live `chat()` после локального обучения и false-positive counterfactual dispatch разобраны в §58; live-проверка всех абляционных флагов остаётся незавершённой. Старые acceptance/pytest не запускались.

## 56. P3: фиксированная абляция readout/TDR без held-out leakage (26.11.2026)

После обучения одной пары Dolly-15k (строка 3, seed 20261127, без checkpoint) один held-out префикс из строки 4 оценён teacher-forced в трёх режимах: полный словарь и mesh без readout/TDR; readout context без TDR; readout context вместе с TDR. Адресный readout bank оставлен в естественном после обучения состоянии — held-out ответные token IDs в него не добавлялись. Во всех режимах mesh decoder оценивает полный словарь 50 257 токенов; held-out ответ содержит 8 BPE-токенов, покрытие полного decoder — 8/8.

| Измерение | Mesh only | Readout | Readout + TDR |
|---|---:|---:|---:|
| Mean NLL на покрытых gold-токенах | 10.791296 | 10.791275 | 10.791275 |
| Top-1 / top-5 на 8 шагах | 0/8 / 0/8 | 0/8 / 0/8 | 0/8 / 0/8 |
| Первый gold rank | 44 314 | 44 273 | 44 273 |
| Адресная ёмкость / выбранные кандидаты | 25 / — | 25 / — | 25 / 25 |
| Gold-цель в TDR адресах | — | — | 2/8 |

Readout меняет входной mesh pattern: на тех же 8 позициях cosine с mesh-only равен 0.989072, средний L2-сдвиг 1.339075; при этом mean NLL меняется лишь на −0.000021, а top-1/top-5 остаются нулевыми. В этом baseline TDR не добавил измеримого действия поверх readout: `pool_a_candidates=pool_b_candidates=pool_c_candidates=0`, `context_injected=false`, `context_norm=0`; последующая инспекция выявила ранний выход TDR full-bank ветки до расчёта query-support. Этот вывод о бездействии TDR заменён контролем после исправления в §57. Неизменное наблюдение: readout физически меняет спайковую траекторию, но полезный token credit на этой паре не установлен; TDR адресует только 2 из 8 целевых BPE. Так как hippocampus обучался в режиме `training_modules=["spiking"]` и не создал эпизод, Pool C остаётся пустым; это не доказывает поломку retrieval production-пути.

Локальное обучение сделало 25/25 mesh updates со спайками; норма обновлений mesh-связей 0.000872. Проход занял 78.449 s, пик памяти 4.96 GB при Job Object лимите 6.35 GB. Источники: `runs/mesh_contextual_v2_p3_context_ablation_corrected_20261126.json` (`conditions`, `mesh_pattern_comparisons`, `training`, `vocabularies`) и `runs/mesh_contextual_v2_p3_context_ablation_corrected_20261126.log`.

Первый exploratory output `runs/mesh_contextual_v2_p3_context_ablation_20261126.json` не является результатом: до первой оценки в адресный банк были добавлены held-out response IDs. После обнаружения этой утечки probe исправлен и повторён с теми же seed/парами; выше приведён только corrected output. Код: `tools/probes/mesh_contextual_v2_p3_context_ablation.py`. Этот опыт не проверяет свободную генерацию, полезность ответа или обобщение. Следующий шаг — live trace обычного `chat()` после короткого mesh-обучения, затем отдельная диагностика, почему TDR не получает эпизодные кандидаты в режиме совместного обучения памяти.

## 57. P3 follow-up: TDR full-bank context support (26.11.2026)

`TokenCandidateIndex.propose()` имел ранний возврат `budget >= n`: все readout-адреса сохранялись, но A/B query-support не вычислялся. В production у свежего обученного состояния банк содержал 25 адресов при retrieval budget 174, поэтому TDR выдавал полный список, но пустые `context_scores`, пока не было Pool C. Это было не ограничение mesh decoder: его словарь и до фикса оставался полным.

Исправлено в `ziwago/cognition/language/tdr.py`: вычисление A/B rank-support теперь не зависит от того, срезает ли retrieval budget список адресов; full-bank режим по-прежнему возвращает все адреса, но передаёт их query-support как context scores. Это меняет только input context к mesh, не создаёт TDR token whitelist и не меняет выходной decoder.

На той же обучающей/held-out паре (seed 20261127, 25 readout адресов, полный словарь 50 257) после фикса A/B стали активны: pool A — 0, 13, 21 или 25 адресов в зависимости от префикса; pool B — 25; `context_injected=true`, `context_norm≈1` на всех 8 шагах; Pool C остался 0. TDR адресовал gold лишь на 2/8 шагах. Внутри этого прогона readout-only дал NLL 10.791721, readout+TDR — 10.791735; обе конфигурации имели 0/8 top-1 и 0/8 top-5. Последний ответный токен сменил победителя 9574→890 при прежнем отсутствии правильного токена в top-5. TDR теперь оказывает измеримое влияние на контекст/ранжирование, но улучшения полезного предсказания пока нет; это проверено на одной короткой teacher-forced паре.

Паттерн mesh относительно mesh-only: readout cosine 0.977155 / L2 1.011031; readout+TDR cosine 0.977249 / L2 1.028059. Спайки присутствовали на 25/25 обучающих обновлениях, mesh update norm sum 0.001006; runtime 80.166 s, пик 4.96 GB при лимите 5.97 GB. Источники: `runs/mesh_contextual_v2_p3_context_ablation_tdrfix_20261126.json` (`conditions`, `mesh_pattern_comparisons`, `training`) и `.log`.

Следующее: проверить обычный полный `chat()` после локального обучения; затем разобраться с TDR address recall (2/8) и подключить обучение эпизодной памяти отдельным контуром. Не запускать широкий sweep: этот результат пока не подтверждает полезную генерацию.

## 58. P1 live chat и factual/ counterfactual dispatch (26.11.2026)

Первый обычный `chat("Why can camels survive for long without water?")` не вошёл в mesh: `CounterfactualSimulator.is_counterfactual_query()` трактовал любое `without` в вопросе как интервенционный маркер, а graph renderer вернул «intervention is ambiguous or unsupported». Это была маршрутизационная ошибка перед генератором, не отказ mesh. Исправлено в `ziwago/cortex/genesis_engine.py`: теперь кроме маркера нужно явное сценарное оформление (`what if`, `if`, `what happens ... without`, или modal `how ... without`). Слова вроде `without` внутри обычного factual `why`-вопроса недостаточно.

После фикса тот же bounded прогон повторён: свежий организм без checkpoint; строка 3 Dolly обучена только `training_modules=["spiking"]`, затем тот же prompt передан через обычный `assistant.chat(max_tokens=16)`. Результат вошёл в `generation_route=beam_decoder`, `main_beam_entered=true`, `fallback_used=false`; grounding был `passive_diagnostic_only`, `enforced=false`. Beam выдал 9 токенов до `sentence_boundary_control`, не EOS. Фактический текст: **“energy periods time time for time with time.”** Это не полезный ответ и подтверждает, что одно-example обучение не восстановило генерацию; EOS здесь не критерий.

На 9/9 выданных mesh-шагов spike count ненулевой (от 952 до 2 042); readout context norm = 1, episodic memory norm = 0, CA3 norm = 0, TDR context norm = 1. Pool B держал 25 кандидатов, Pool A вырос с 0 до 25 по мере появления префикса, Pool C оставался 0. Это показывает живой TDR/readout → mesh путь, но свежая модель не имеет эпизодного сигнала CA3/hippocampus. Локальное обучение дало 25/25 спайковых target updates, `synaptic_mesh_update_norm_sum=0.001006`; весь train+chat занял 65.609 s, пик 4.67 GB при лимите 6.21 GB.

Источники: `runs/mesh_contextual_v2_p1_chat_trace_after_dispatch_fix_20261126.json` (`training`, `chat.token_trace`) и `.log`. Первый dispatch-only результат, завершившийся counterfactual-шаблоном без mesh, сохранён как `runs/mesh_contextual_v2_p1_chat_trace_20261126.json`; он был диагностическим триггером и не считается поколением mesh. Проверка эпизодного write/retrieval выполнена в §59.

## 59. P1/P3: эпизодная адресация CA3 и продолжение после prefix drift (26.11.2026)

Совместное локальное обучение одной Dolly-пары с `training_modules=["spiking", "hippocampus"]` записало 1 эпизод. Первая трасса показала: retrieval действительно находил `dht_episode_id=0`, query cosine был 0.996114, префикс на старте совпадал, но голос памяти обнулялся, потому что сравнивался query-time `predicted_next` с конечным `episode[2]` CA3; cosine был −0.198967. Запись теперь сохраняет `query_ca3_prediction` того же post-query/motor шага, который используется первым token-step retrieval; `Hippocampus.store_episode()` явно сохраняет этот валидированный tensor в language payload. Совпадающая репрезентация дала CA3 cosine +0.125886, recall weight 1.0087 и положительный strength 0.125397.

Затем первая mesh-победа всё ещё была неверным `energy` вместо сохранённого первого токена ответа. Старое сравнение требовало точного совпадения всего префикса и на следующем шаге сразу отрезало память. Оно заменено на soft pointer traversal: prompt/CA3 выбирают эпизод, pointer продолжает с позиции текущего BPE-префикса, а несоответствия уменьшают его контекстный вес как `1/(1 + mismatch_count)`. Этот голос только формирует Pool C context; полный token decoder сам выбирает выход.

На live free-run trace `energy periods time time for time with time.` episodic norm и Pool C (16 кандидатов) оставались ненулевыми на всех 9 emitted tokens; prefix-recovery gains шли от 1.0 на первом шаге к 0.111111 на восьми несовпадениях. Тем не менее ответ не изменился по сравнению со spiking-only запуском и полезным не стал. Это подтверждает, что hippocampal retrieval теперь доходит через prefix drift до mesh, но не подтверждает, что одномерное обучение и текущий decoder умеют превратить этот cue в правильную последовательность. Нужны больше вариантов знаний и локальная атрибуция readout/mesh credit.

Источники и код: `runs/mesh_contextual_v2_p1_chat_trace_hippocampus_soft_pointer_20261126.json` (`training`, `chat.token_trace[*].tdr.pool_c_retrieval`) и `.log`; `ziwago/organism/flat.py`, `ziwago/organism/integrated.py`, `ziwago/memory/hippocampus.py`, `ziwago/memory/dual_hippocampus.py`.

## 60. P3: сравнение локального обучения трёх контуров (26.11.2026)

Выполнен одинаковый трёхрукавный прогон со свежими организмами без checkpoint и одним seed `20261127`: `spiking_only`, `hippocampus_only`, `joint`. Каждая ветвь получила одни и те же 3 пары (94 целевых токена): один факт Dolly-15k о верблюдах и две контролируемые переформулировки того же знания. Адресный банк заполнялся только токенами обучающих ответов и EOS; полный словарь mesh decoder — 50 257 токенов. Обе ветви генерации использовали обычный `assistant.chat(max_tokens=16)` с одинаковыми вопросами: исходным и новой формулировкой. Это диагностическая мини-абляция, не benchmark и не оценка обобщения.

| Режим | Локальный сигнал обучения | Два результата обычного `chat()` | Что подтверждено |
|---|---|---|---|
| `spiking_only` | 65/65 обучающих обновлений имели спайки и ненулевые признаки; `synaptic_mesh_update_norm_sum=0.016397`; hippocampal episodes 0/3 | оба запроса выдали `..` за 2 токена; 2/2 генерационных шага со спайком; memory/Pool C 0/2 | SNN-путь и локальная пластичность активны, полезный текст не получен |
| `hippocampus_only` | 3/3 эпизода записаны; спайковых обучающих обновлений 0/0; `synaptic_mesh_update_norm_sum=0` | знакомый: `Wonder coughing landedWonderWonder sloganWonder slogan ricutionWonder hypot taskWonderWonderocl`; новая формулировка: `landed OyWonder slogan landed landed ladevilOOOO coughing coughing sloganWonder sloganWonderWonder`; 15/16 и 15/16 шагов имели episodic context и Pool C | эпизоды проходят в mesh; одного эпизодного голоса недостаточно для последовательного декодирования знания |
| `joint` | 65/65 обновлений со спайками и ненулевыми признаками; 3/3 эпизода записаны; `synaptic_mesh_update_norm_sum=0.0148` | оба запроса выдали `..` за 2 токена; memory/Pool C 2/2 | совместное обучение включает оба канала, но полезной синергии на выходе пока нет |

Во всех трёх ветвях beam decoder был реально вызван; `fallback_used=false`, `grounding_enforced=false`. Короткий `..` не был отказом grounding: mesh выбрал точку дважды, после чего `flat.py` завершил генерацию как `sentence_boundary_control` на пунктуации (`ziwago/organism/flat.py`, код около строки 2798). Следовательно, нынешний контроллер границы предложения ограничивает наблюдаемую длину, но не является причиной первоначально неверного выбора точки. У hippo-only при инференсе также наблюдались спайки (15–16 из 16 шагов), хотя во время обучения спайковый модуль не обновлялся: это фоновая активность свежего SNN, а не доказательство спайкового обучения.

### Вывод и следующий диагностический шаг

Результат локализовал прогресс и блокер: оба локальных обучающих механизма срабатывают, а эпизодный контекст действительно подаётся в mesh. Ранжирование первого токена и first-token targets сняты отдельно ниже, в §61.

Ограничение вывода: всего один факт, три близкие обучающие пары, 94 целевых токена на ветвь, свежее состояние без checkpoint. Это не подтверждает устойчивую генерацию, семантическое обобщение или превосходство одного режима. Полный прогон занял 486.4 с; `limited_run` завершился кодом 0, пик 4.73 ГБ при Job Object лимите 5.51 ГБ. Источники: `tools/probes/mesh_contextual_v2_p3_three_arm_training.py`; `runs/mesh_contextual_v2_p3_three_arm_training_20261126.json` и `.log`.

## 61. P3 first-choice autopsy: mesh scores перед генерацией (26.11.2026)

В том же протоколе добавлена probe-only телеметрия полного mesh-распределения на позиции 0: top-12 сырых scores и ранг первых BPE-токенов трёх обучающих ответов. Тренировочный набор, seed `20261127`, два обычных chat-запроса и три режима остались прежними. Повтор занял 470.821 с; `limited_run` завершился кодом 0 за 7.9 мин, пик 4.73 ГБ при Job Object лимите 6.17 ГБ.

| Режим / запрос | Выбранный top-1 | Первые обучающие токены | Содержательные кандидаты из факта |
|---|---|---|---|
| spiking / знакомый | `.` 0.7120 | ` Cam` ранг 48, 0.1355 | `water` #2 0.5606; `fat` #3 0.5359; `energy` #4 0.5328; `hump` #7 0.3876 |
| spiking / переформулировка | `.` 0.6531 | ` Cam` #47, 0.1255; `A` #23, 0.1822; `St` #13, 0.2005 | `energy` #2 0.5345; `water` #3 0.4978; `fat` #5 0.4517 |
| joint / знакомый | `.` 0.7220 | ` Cam` #47, 0.1415 | `energy` #2 0.5513; `fat` #3 0.5510; `water` #4 0.5479; `hump` #6 0.3967 |
| joint / переформулировка | `.` 0.6845 | ` Cam` #48, 0.1296 | `water` #2 0.5668; `energy` #3 0.5230; `fat` #4 0.5211 |
| hippocampus / знакомый | `Wonder` | ` Cam` #48 080, −0.0017 | Ни `water`, `fat`, `energy`, ни `hump` нет в top-12 |
| hippocampus / переформулировка | ` landed` | ` Cam` #48 585, −0.0018 | Ни один из четырёх ключевых терминов факта не попал в top-12 |

Scores в таблице — сырые mesh scores, не вероятности. В spiking/joint победа `.` опережает лучший тематический термин на 0.118–0.171 score.

### Интерпретация

1. В spiking-only и joint первое состояние уже поднимает лексику правильного факта: `water`, `fat`, `energy`, `hump` стоят в top-2…8. Это тематическая ассоциация в mesh, но не доказательство полноценного понимания. Первая BPE-позиция целевого ответа (` Cam`) остаётся на ранге 47–48: начальная часть последовательности не получает достаточного credit, поэтому decoder выбирает тематический термин или пунктуацию вместо правильного первого токена.
2. Совместное обучение не улучшило этот первый выбор относительно spiking-only: top-1 всё ещё точка, целевой ` Cam` остаётся около ранга 47, а полезные термины находятся на близких местах. Hippocampus добавил измеримый context/Pool C в §60, но положительная добавка к первому рангу ответа пока не показана.
3. Hippocampus-only ставит случайные BPE-фрагменты выше целевых токенов, несмотря на записи и ненулевой Pool C. Это ожидаемый разрыв между доставкой эпизодного cue и отсутствием обученного mesh decoder; не свидетельство того, что запись не дошла.
4. `sentence_boundary_control` срабатывает после второго выбранного токена `.`. Он объясняет короткую длину, но не исходный выбор точки: первый top-1 уже `.` в сыром полном mesh-распределении. В этих случаях нет grounding rejection и нет fallback.

### Проверка alignment первой позиции

Кодовый проход не обнаружил off-by-one или маски кандидатов на первой позиции. `train_wave_with_neuromodulator_reward()` формирует `response_targets=[*r_ids, EOS]`, затем для `pos=0` вызывает `_language_token_components(q_vec, prefix=[], pos=0)` и передаёт первый gold BPE в `SpikingLanguageLoop.learn()`. В генерации `_language_token_distribution()` также декодирует при пустом префиксе, `pos=0`, по полному `spiking_language_loop.token_ids`; TDR/readout не ограничивают output vocabulary, и после mesh нет второго token-logit источника. Ссылки: `ziwago/organism/flat.py:1794, 2279, 2283`; `ziwago/cortex/spiking_language.py:124`.

Значит, пока не подтверждена ошибка выравнивания: проблема уже локализована внутри качества/силы local credit на первом BPE-переходе. Следующий измерительный шаг — на одном и том же fresh seed снять full-vocabulary teacher-forced rank/NLL первого target до и после этих 3 пар, вместе с нормой изменения `w_projector` и mesh. Это покажет, подняло ли обучение ` Cam` вообще и насколько; не добавлять запрет пунктуации, который только скрыл бы настоящий rank.

Источники: `runs/mesh_contextual_v2_p3_first_choice_20261126.json` и `.log`; probe: `tools/probes/mesh_contextual_v2_p3_three_arm_training.py` (функция `_capture_first_mesh_distribution`); генерационный stop path: `ziwago/organism/flat.py` около строки 2798.

## 62. P3 first-target credit: teacher-forced до/после обучения (26.11.2026)

**Ограничение контрольного сравнения:** fresh baseline и post-training rank не сняты из одинакового dynamic state. Post scorer использовал recurrent state, оставшийся после учительской траектории. Поэтому числа после обучения ниже описывают end-state, но не изолированный эффект обновлённых весов. Event-level same-feature credit и изменение весов остаются прямыми измерениями. Полный 3-pair same-state повтор завершился на Job Object cap до записи результата (код 3221225477; пик 6.51 ГБ при лимите 6.62 ГБ); уменьшенный one-pair контроль успешно выполнен и приведён в §66.

В том же seed `20261127` и на тех же трёх train-парах измерен полный mesh decoder rank/NLL единственного первого target BPE (` Cam`) до и после локального обучения. Prompt ровно совпадает с первой обучающей парой. До обучения три ветви дают идентичную базу: rank 44 239 / 50 257, NLL 10.82609, score −0.001185, winner ` hypot`.

| Режим | Rank / NLL до | Rank / NLL после | Изменение весов |
|---|---:|---:|---|
| spiking-only | #44 239 / 10.82609 | #48 / 10.72030 | `w_projector` Δnorm 2.13322 (norm 5.06505 → 5.49466); temporal encoder Δnorm 0.32207; mesh update norm sum 0.016397; 65 token updates |
| hippocampus-only | #44 239 / 10.82609 | #49 867 / 10.82733 | `w_projector` Δnorm 0; encoder Δnorm 0; 3 эпизода записаны, SLL updates 0 |
| joint | #44 239 / 10.82609 | #44 / 10.71017 | `w_projector` Δnorm 2.13313 (norm 5.06505 → 5.49469); encoder Δnorm 0.31202; mesh update norm sum 0.014826; 65 token updates и 3 эпизода |

### Что следует из замера

После обучения в end-of-training состоянии наблюдались rank ` Cam` #48 (spiking-only) / #44 (joint) и более низкий first-token NLL. Из-за несброшенной динамики это не доказывает чистое улучшение весами. Прямые обновления SLL projector/encoder подтверждены, но причинный эффект на first token при одном и том же динамическом старте не закрыт. Hippocampus-only не меняет projector/encoder; rank/NLL из конечного состояния немного отличаются от fresh baseline, но также смешивают память и остаточную динамику.

First-choice trace §61 показывает end-state winner `.`. Исправленный per-token ledger в §65 подтверждает, что gold first-token событие получает положительный локальный credit, а punctuation/EOS columns накапливают более крупные обновления. Следующий узкий анализ — cosine/nearest-neighbor между feature позиции 0 и поздних period/EOS позиций. Не вводить маску пунктуации.

Источник: `runs/mesh_contextual_v2_p3_first_target_credit_20261126.json` и `.log`; локальный замер добавлен в `tools/probes/mesh_contextual_v2_p3_three_arm_training.py` (`_teacher_forced_first_target`); обучение target: `ziwago/organism/flat.py:2279-2283`, `SpikingLanguageLoop.learn`: `ziwago/cortex/spiking_language.py:124`.

## 63. Wiring перехода в рекуррентный spiking mesh (26.11.2026)

Статический проход по живому пути подтвердил, что токеновый выход идёт не через независимые expert logits:

1. `_language_token_components()` строит единый входной cue из query/последнего токена и доступных readout, episodic, TDR, CA3 источников.
2. `SpikingLanguageLoop.step()` передаёт его в `IntegratedOrganism.present()`; каждый dwell tick вызывает `MoECortex.step()`.
3. `MoECortex.step()` сохраняет зональные raster отдельно и вызывает `CorticalSynapticMesh.integrate(spikes_by_zone, gate_weights, chemistry, tick_id)`. Меш применяет локальный `ATP/(1+(ADO/0.35)^2)` и global `p_release`, выбирает chemically qualified winner по каждой популяции и объединяет его с рекуррентным полем; ACh модулирует recurrent retention.
4. `ZoneEventFrame` хранит zonal spikes, `MeshChemicalSnapshot`, winner zone и mesh activity. `SpikingLanguageLoop.cortical_features()` использует именно последовательность `frame.mesh_activity`, преобразует её temporal encoder-ом и `w_projector` выдаёт scores по полному vocabulary.

Это подтверждает действующий цикл «зоны → химически квалифицированная рекуррентная mesh → temporal population features → один decoder». Внутри сетки нет сложения token logits разных модулей; действует competition + recurrence. Global scalar chemistry остаётся в snapshot; непосредственно в mesh dynamics используются `p_release` и ACh, тогда как остальные оси доступны колонкам и пластичности. `zone_load` переносится в snapshot, но формула его воздействия намеренно не задана и сейчас он не участвует в `integrate()`.

Чтобы дальше отлаживать именно передачу, а не наличие финального raster, в `MoECortex.step()` добавлена zonal telemetry в `ZoneEventFrame.recurrent_telemetry`: по каждой зоне пишутся router weight, spike norm/fraction, local ATP/ADO/load, mesh chemical gain и доля популяций, выигранных зоной; отдельно — используемые глобальные оси химии и общая mesh telemetry. Скалярные zonal метрики упакованы в тот же device-to-host transfer, поэтому не добавляют CUDA sync на каждую зону. `_language_token_distribution()` теперь сохраняет компактные frame rows как `mesh_event_frames` в token evidence trace. Это только наблюдаемость; решения и веса не меняются.

### Починенная потеря CA3 confidence

До фикса `_language_apical_cue()` уже умножал cue на `apical_resonance`, но финальный сборщик ещё раз нормировал каждый источник по отдельности. Любая ненулевая слабая CA3-активация становилась в mesh input unit vector и теряла confidence. Сборщик теперь оставляет равную нормализацию для базовых контекстов, но добавляет CA3 cue с исходным resonance gain. В диагностическом camel-прогоне CA3 norm была 0, поэтому этот wiring fix не объясняет прежний выбор точки и не меняет интерпретацию first-token результата. На cold start `apical_feedback_enabled=False`; флаг включается после успешного SWR apical replay (`organism_core.py`), тогда как online Pool C может работать раньше. Нулевая CA3-ветка короткого обучения поэтому соответствует текущему cold-start контракту, а не отсутствию записи эпизодов.

Осталось измерить source calibration: `readout_context`, `episodic_context` и `tdr_context` сейчас сами возвращают нормированные векторы, поэтому модуль абсолютной силы соответствующего evidence также теряется; без сопоставимых score scales не вводить для них ручные веса. Следующий шаг после token-column ledger — same-input абляция CA3/readout/episodic/TDR с фактическим mesh pattern и target-rank, а затем решить, какой evidence confidence должен масштабировать каждый поток.

Источники: `ziwago/organism/flat.py:1545-1580, 1860-1910`; `ziwago/organism/integrated.py:248-350, 515-523`; `ziwago/cortex/moe_cortex.py:1130-1320, 2049-2160`; `ziwago/cortex/spiking_language.py:66-99`. Проверка синтаксиса: `python -m py_compile ziwago/organism/flat.py tools/probes/mesh_contextual_v2_p3_three_arm_training.py` — прошла; pytest не запускался.

## 64. Оставшийся управляющий путь: адаптивный dwell (26.11.2026)

В переходе к единому mesh остаётся отдельный управляющий сигнал, который не выбирает токен, но меняет вычислительный бюджет. `flat.py` рассчитывает `dwell_value_signal` из нормированной энтропии `basal_logits` и передаёт его в `IntegratedOrganism.present()`. `allocate_dwell_budget()` затем оценивает дополнительные тики по этому сигналу, DA-модуляции и цене ATP. В коде это явно описано как прозрачная эвристика, а не обученная оценка ценности.

Это не второй выходной decoder: production token scores по-прежнему создаёт temporal mesh decoder. Но сигнал энтропии приходит от dendritic readout до mesh. Поэтому абляция readout меняет и сам вход, и число dwell-тиков: при отключённом readout нулевой/плоский логитный вектор даёт высокую энтропию, что способно увеличить бюджет mesh. Если сравнивать readout on/off без контроля фактических тиков, эффект readout будет смешан с эффектом дополнительного вычисления.

До оценки источников следует записывать `allocated_ticks` и либо фиксировать один dwell-бюджет для парных source-ablation условий, либо явно считать dwell отдельным причинным каналом. Не следует сейчас менять эвристику на произвольный коэффициент. Следующий архитектурный шаг — вывести ценность дополнительного вычисления из состояния самой mesh/химии и обучать эту политику локально; пока это не сделано, текущая readout-энтропия остаётся временной управляющей связью.

Источники: `ziwago/organism/flat.py:1583-1613`; `ziwago/organism/integrated.py:268-279, 351-411`.

## 65. P3: per-token credit и пунктуационный attractor (26.11.2026)

**Уточнение:** post-training rank из этого microset является end-of-training наблюдением, потому что динамическое состояние не сбрасывалось перед оценкой. Оно не доказывает, что одни только веса сделали точку победителем при том же стартовом состоянии. Полный 3-pair same-state контроль остановился на Job Object cap; затем уменьшенный one-pair контроль с тем же dynamic start завершился успешно (§66). Он показывает, что в этой паре обученные веса сами по себе могут поставить точку выше стартового слова; остаточная динамика не является единственным объяснением. Exposure counts и per-event projector updates измерены прямо, но feature-overlap и перенос за пределы этой пары остаются открытыми.

Исправленный probe получил BPE точки из gold-ответов: ID `13` (`.`). Ранее использованный standalone ID `764` означал `" ."` и для этого измерения неверен; соответствующий предыдущий ledger надо игнорировать. Прогон выполнен на свежих организмах без checkpoint, одинаковом seed `20261127`, одном microset из 3 формулировок и полном decoder vocabulary `50 257`; в каждом плече выполнено 65 SLL updates. Источники: `tools/probes/mesh_contextual_v2_p3_token_column_credit.py`, `runs/mesh_contextual_v2_p3_token_column_credit_contextual_period_20261126.json` и `.log`; baseline: `runs/mesh_contextual_v2_p3_token_column_credit_baseline_contextual_20261126.json` и `.log`.

До обучения первый target ` Cam` имел rank `44 239` и raw score `-0.001185`; точка — rank `7 691`, score `0.001033`; EOS — rank `45 522`, score `-0.001321`. В `spiking_only` после обучения: точка rank `1` / `0.645652`, EOS rank `2` / `0.507272`, ` Cam` rank `48` / `0.104636`; first-target NLL изменился `10.82609 → 10.72030`. В `joint`: точка rank `1` / `0.647930`, EOS rank `2` / `0.499983`, ` Cam` rank `44` / `0.114773`; NLL `10.82609 → 10.71017`.

Супервизия содержала 4 gold-вхождения точки, 3 EOS и одно ` Cam`. Суммарная норма изменения projector-колонки точки равна `0.77748` в `spiking_only` и `0.76594` в `joint`; для ` Cam` — `0.15460` в обоих плечах. Feature-aligned credit по собственным gold-событиям: `0.86136` для точки против `0.15486` для ` Cam`. При этом непосредственно на первом событии с gold ` Cam` score цели вырос примерно с `-0.00058` до `0.15427`, а score точки слегка снизился (`0.00108 → 0.00107`). Значит, first-target label/alignment работает; последующие события делают пунктуацию чрезмерно сильной для начального контекста.

One-pair same-state контроль §66 подтверждает, что обученные веса могут сделать точку first-position победителем даже при неизменном recurrent start; остаточная динамика не объясняет всё. Но точный механизм ещё не локализован: частота gold punctuation и сходство контекстных features остаются возможными факторами, а vectors в полном 3-pair ledger не сохранялись. Этот microset и raw logits не подтверждают перенос. Следующий узкий замер: cosine/nearest-neighbor между feature позиции 0 и поздними period/EOS features в одной траектории, затем проверить контекстную разделимость без ручного штрафа пунктуации.

Для управления генерацией это важно: free-run стартовый argmax может превратиться в точку даже если gold first-token update сам по себе полезен. Не вводить маску точки и не принимать EOS как основную метрику; проверить распределение первых токенов и связность ответа на тех же запросах после исправления credit-разделения.


## 66. P3: one-pair same-state контроль first-token (26.11.2026)

Чтобы отделить веса от остаточной dynamics при текущем лимите RAM, выполнен уменьшенный контроль на первой фиксированной train-паре, только `spiking_only`, seed `20261127`, полный decoder vocabulary. До обучения snapshot одной стартовой dynamic state; pre/post scores снимались с восстановлением этого состояния при сохранении learned weights. До обучения `Cam` rank `44 221`, NLL `10.82609`, что совпало с fresh baseline. После 24 SLL updates из той же dynamic state: `Cam` rank `20`, NLL `10.68442` (ΔNLL `−0.141675`); точка стала rank `1` / score `0.334431`, EOS — rank `2` / `0.186938`, `Cam` score `0.140499`. Значит, на этой одной паре learned weights themselves достаточно, чтобы точка выиграла у `Cam` даже без остаточного training state; recurrent carryover не является единственной причиной. При этом `Cam` существенно поднялся с #44 221 до #20, то есть его локальный сигнал полезен, но ещё не доминирует.

В первой gold `Cam` event его score на той же feature вырос `−0.000583 → 0.154272`; score точки на этом event слегка снизился `0.001076 → 0.001073`. В одной паре supervision было: `Cam` 1, period 2, EOS 1. Суммарная projector-column Δnorm: period `0.37535`, `Cam` `0.15477`, EOS `0.21597`. Это согласуется с позиционно-обобщённым credit, но пока не различает частоту targets и близость mesh features.

Прогон завершён за `65.8` с, пик `4.66` ГБ при Job Object cap `6.93` ГБ. Это диагностическая one-pair проверка, не benchmark и не generalization result. Полный 3-pair same-state run ранее не вместился в текущий cap; его end-state rank не путать с этим парным сравнением. Артефакты: `runs/mesh_contextual_v2_p3_token_credit_onepair_baseline_20261126.json` и `.log`; `runs/mesh_contextual_v2_p3_token_credit_onepair_same_state_20261126.json` и `.log`. Запуск: `tools/probes/mesh_contextual_v2_p3_token_column_credit.py --pair-limit 1 --arm spiking_only --same-state-first-position`.


## 67. P3: позиционная разделимость mesh features (26.11.2026)

Для той же одной пары и seed `20261127` снят teacher-forced feature trace на полном ответном пути: untrained fresh baseline и trained `spiking_only`, каждый с одинаковым динамическим стартом внутри своего прогона. Сравнение использует 24 gold-позиции, включая две точки и EOS. В baseline mean cosine feature позиции 0 с content positions был `0.80489`, с двумя period positions — `0.81585`, с EOS — `0.82676`. После одного обучения content mean был `0.81298`, period mean — `0.85381` (по двум позициям: `0.84702`, `0.86060`), EOS — `0.74608`. Точка была rank `6 043` и `20 518` на двух gold period-позициях до обучения; после обучения обе точки и сам first position дали точке rank `1`. `Cam` при same-state first-position оценке поднялся с #44 221 до #20.

Общий cosine высокий уже в untrained сети: контекст ответа остаётся похож на позицию 0. Обучение немного усилило общую similarity (`0.805 → 0.813` для content) и заметнее — similarity поздних точек с pos0 (`0.816 → 0.854`). Это согласуется с недостаточной контекстной разделимостью и обучением punctuation column на общих query-driven features; но только две точки в одной паре не доказывают причинную роль cosine. Не вводить hard-coded запрет на точку. Следующая архитектурная задача — усилить различимость состояния mesh между началом/серединой/границей ответа через обучаемый рекуррентный контекст/REC, затем повторить такой же trace на нескольких типах ответа.

В том же пути ненулевой spike count зарегистрирован на `24/24` позициях и в baseline, и после обучения; диапазоны суммарного spike count за token presentation были `38–4 096` до и `55–4 096` после. Это подтверждает активность контура в данном коротком trace, но не измеряет firing fraction или устойчивость активности на длинном горизонте. Источники: `runs/mesh_contextual_v2_p3_token_credit_onepair_feature_baseline_20261126.json`, `.log`, `runs/mesh_contextual_v2_p3_token_credit_onepair_features_20261126.json`, `.log`; probe `tools/probes/mesh_contextual_v2_p3_token_column_credit.py`.

## 68. P1: граница между рекуррентной mesh и SON/REC (26.11.2026)

Проверен живой путь от предыдущего токена до следующего mesh-decoder шага. В `_language_token_components()` предыдущий surface-token входит через `previous[-1]`; туда же попадают syntax/query, readout, эпизодный и TDR контексты и confidence-scaled CA3 cue. `life.present()` передаёт zonal spikes и отдельную химию в `CorticalSynapticMesh.integrate()`. Mesh использует `population_state` предыдущего mesh tick, химию зон и global release/ACh; `SpikingLanguageLoop.learn()` передаёт decoder population credit к zonal и recurrent eligibility weights. Это уже реальная внутренняя рекуррентность основного спайкового пути, а не независимый token-head.

Отдельно проверен `SONReflectiveColumn`. В production beam-пути он вызывается **после** каждого рассматриваемого токена и обновляет `running_thought_vec`/`r_son`; ветвевой snapshot сохраняет и восстанавливает это состояние корректно. Однако следующий `_language_token_components()` его не читает. `observe_and_reflect_step()` вызывается с `learn=False`, поэтому его SON readout не получает языковой task-credit в генерации. Его verdict используется для остановки на границе предложения и для последующего VTE-ранжирования целых черновиков; `last_son_free_energy` не входит в beam `normalized_score`. Значит, snapshot обеспечивает изоляцию ветвей, но сам по себе не создаёт SON→mesh feedback.

**Архитектурное решение по текущему коду:** внутреннюю REC-функцию основного token pipeline сейчас выполняет рекуррентное состояние `CorticalSynapticMesh` вместе с обратной подачей уже декодированного токена на следующем шаге. SON — отдельный наблюдатель и whole-draft ranker/stop controller, не обученный контекстный embedder mesh. Не следует просто добавлять `r_son` в 64D mesh input: для этого нет согласованной обучаемой проекции или token-credit контракта; такой путь был бы новой неподтверждённой добавкой и мог бы стать вторым голосом.

**Оставшийся переход:** если SON должен стать частью рекуррентного контекста, сначала определить единый local-credit контракт от mesh-decoder ошибки к SON-state representation, затем сделать её state-conditioned modulation внутри mesh (не отдельные logits) и добавить provenance/ablation telemetry. До этого сохранять роли раздельными: learned mesh recurrence — внутренняя вычислительная петля токена; SON/VTE — оценка и рефлексия траектории. Следующая точечная работа — измерить позиционную информацию в реальном `population_state` до/после токена и проверить, обучается ли она различать начало/середину/границу без эвристики по пунктуации.

Источники: `ziwago/organism/flat.py:727-752, 1476-1580, 1801-1896, 2803-2816, 2937-2966, 3752-3773`; `ziwago/cortex/moe_cortex.py:1203-1396`; `ziwago/cortex/spiking_language.py:12-180`; `ziwago/cortex/son_reflection.py:176-321`. Это source audit; отдельный runtime ablation этой связи в этой итерации не выполнялся.

## 69. P3: позиционная разделимость реального mesh state (26.11.2026)

Расширен существующий teacher-forced trace: помимо decoder features он сохраняет cosine `CorticalSynapticMesh.population_state` каждой gold-позиции к state позиции 0, norm состояния, gold-rank и spike count. Прогнаны свежий baseline и `spiking_only` на одной Dolly-паре, seed `20261127`, без checkpoint; в обученном плече было 24 SLL updates, а post-training trace восстановил тот же начальный dynamic state при сохранении learned weights. Оба прогона выполнены под `limited_run` с RAM cap `6.91/7.04 ГБ`, CPU cap `40%`; пик памяти `4.66 ГБ` у обученного и `4.59 ГБ` у baseline.

| Относительно `pos0` | Untrained mesh state | Trained mesh state | Decoder features: untrained → trained |
|---|---:|---:|---:|
| Content mean | `0.89206` | `0.89233` | `0.81418 → 0.82188` |
| `.` mean (2 позиции) | `0.87984` | `0.89425` | `0.81585 → 0.85381` |
| EOS | `0.89024` | `0.85123` | `0.82676 → 0.74608` |

Сырая mesh-state similarity высока уже до обучения и почти не меняется для content; обучение заметно сильнее увеличивает сходство точек с начальным состоянием и уменьшает сходство EOS с ним. На том же trained trace обе точки имели rank `1`, а EOS — rank `6`; это согласуется с пунктуационным attractor и с недостаточной фазовой разделимостью, но одна пара не устанавливает причинность. Высокий cosine сам по себе не равен отсутствию информации: активности не центрировались, а случайный/перемешанный контроль и межпримерная выборка не снимались. Поэтому результат — диагностический сигнал для обучения recurrent context, а не основание менять топологию или вводить токенный запрет.

Изменён только диагностический probe: `tools/probes/mesh_contextual_v2_p3_token_column_credit.py` теперь добавляет mesh-state cosine/norm к каждой position row. Артефакты: `runs/mesh_contextual_v2_p3_rec_state_baseline_20261126.json`, `.log`; `runs/mesh_contextual_v2_p3_rec_state_probe_20261126.json`, `.log`. Baseline запущен с `--phase baseline --pair-limit 1 --capture-position-similarity`; trained — с `--pair-limit 1 --arm spiking_only --same-state-first-position --capture-position-similarity` и соответствующим one-pair baseline. `py_compile` прошёл; оба ограниченных прогона завершились кодом 0. Это короткий held-out не является: обучающий и измеряемый пример совпадают, значит, это не оценка обобщения.

## 70. P1: time-aligned local credit для зональных и recurrent mesh-связей (27.11.2026)

### Найденный разрыв

`SpikingLanguageLoop.cortical_features()` кодирует dwell trajectory в 4 временных bins. Decoder CE формирует `population_credit` формы `[4, population]`, однако прежний вызов `CorticalSynapticMesh.learn(population_credit.mean(dim=0))` схлопывал четыре разных ошибки в один вектор. Затем он применял этот средний сигнал к eligibility, накопленной по всем mesh ticks. Связь обучалась, но её обновление не различало, какой dwell tick дал вклад в тот token score.

### Что изменено

`CorticalSynapticMesh.integrate()` теперь может вернуть tick-local eligibility snapshots для zonal и recurrent рёбер. `MoECortex.step()` захватывает их только когда `IntegratedOrganism.tick()` открыл локальную пластичность; обычная генерация не клонирует эти матрицы. `ZoneEventFrame` передаёт снимки в `SpikingLanguageLoop.learn()`. Новый `_temporal_bin_credit_to_ticks()` распределяет decoder-bin credit обратно по тем самым интервалам adaptive pooling, а `CorticalSynapticMesh.learn()` обновляет каждую tick eligibility соответствующим credit и делит итог на число decoder bins, сохраняя масштаб прежнего локального правила. Старые callers без tick frames используют явный vector fallback. Новых persistent model fields нет; restore migration не требуется. В отчёте волны появились `synaptic_mesh_time_resolved_credit_tokens/ticks`.

### Проверка и границы результата

`py_compile` прошёл для изменённых runtime/probe-файлов. Под `limited_run` выполнены one-pair same-state (24 target updates / 96 frames, пик `4.66 ГБ`) и три варианта ответа (65 updates / 260 frames, пик `4.70 ГБ`); оба завершились кодом 0. One-pair выбор первого токена не изменился: `Cam` rank `44 221 → 20`, same-state ΔNLL `−0.141676`; точка осталась rank 1. Весовые изменения у mesh немного сократились относительно старого усреднённого маршрута: one-pair recurrent/zonal `0.000737/0.001466 → 0.000659/0.001193`.

На трёх парафразах old → time-resolved суммы фактических recurrent/zonal weight deltas были `0.005656/0.011479 → 0.005882/0.011428`. Семь punctuation/EOS событий из 65 по-прежнему дали около `22.0% → 22.2%` recurrent и `32.7% → 31.2%` zonal delta. Значит, исправлена временная адресация credit, но punctuation-first не устранён и качество генерации этим изменением не доказано. Этот сигнал указывает на оставшуюся проблему контекстной разделимости/повторяющейся decoder supervision; фиксировать eligibility decay или вводить штраф за пунктуацию пока не обосновано.

Артефакты: old-credit контроль `runs/mesh_contextual_v2_p3_rec_credit_probe_20261126.json`, `runs/mesh_contextual_v2_p3_rec_credit_threepair_20261127.json`; time-resolved `runs/mesh_contextual_v2_p3_time_resolved_credit_20261127.json` и `runs/mesh_contextual_v2_p3_time_resolved_credit_threepair_20261127.json` с соседними `.log`. Probe: `tools/probes/mesh_contextual_v2_p3_token_column_credit.py`. Проверки были source/compile и ограниченными тренировочными probes; полный pytest и free-run acceptance не запускались.

## 71. P3: убрать повторный query-cue при старте ответа (27.11.2026)

В `_language_token_components()` находка оказалась конкретной: при пустом response prefix `previous[-1]` был назначен равным `syntax_query`, а затем `mesh_base_inputs` добавлял его рядом с уже явным `syntax_query`. Код трактовал query fallback как будто это embedding предыдущего surface-token. Теперь mesh получает query один раз на первой позиции; `previous[-1]` добавляется только при непустом prefix. Источники не усредняются и веса не добавляются. Fallback `previous=[query, query, query]` для dendritic readout оставлен без изменений: сначала нужно измерить его роль отдельно.

### Парный результат

Сравнение выполнено на одинаковом seed `20261127`, без checkpoint, для одной и той же 3-пары Dolly microset. Свежий baseline при удалении второго mesh-query почти не изменился: first-target rank `44 221 → 44 235`, NLL `10.826091 → 10.826093`, top token остался `hypot`. После one-pair same-state обучения `Cam` изменился `#20 → #19`, ΔNLL `−0.141676 → −0.146489`; точка сохранила rank `1`, то есть главная free-run гипотеза не снята.

На 65-update варианте трёх ответов first-target end-state rank остался `#48`, а NLL сдвинулся `10.72030 → 10.69435`. В том же отчёте доля punctuation/EOS в фактических mesh-weight deltas уменьшилась: recurrent `22.16% → 18.29%`, zonal `31.22% → 26.78%` при тех же 7 из 65 punctuation/EOS targets. Общий mesh update norm `0.016504 → 0.014513`. Это умеренный эффект на train microset; отсутствие same-state сравнения для этого трёхпары end-state rank и отсутствие free-run/held-out не позволяют считать его качественным выигрышем.

Фикс оставлен как очистка контракта входа: на старте нет surface predecessor, поэтому один query-cue передаёт его правильно. Следующий подозрительный участок — три query-вектора, которыми заполняются пустые лаги `v_prev2/v_prev1/v_cur` dendritic readout, плюс отдельный `q_vec`. Проверить их фактический вклад в `readout_context` и mesh pattern, затем решить, нужен ли нулевой/learned start context. BOS и токенный штраф не вводились.

Артефакты: `runs/mesh_contextual_v2_p3_single_query_baseline_20261127.json/.log`, `runs/mesh_contextual_v2_p3_single_query_trained_20261127.json/.log`, `runs/mesh_contextual_v2_p3_single_query_baseline_threepair_20261127.json/.log`, `runs/mesh_contextual_v2_p3_single_query_credit_threepair_20261127.json/.log`. Изменён `ziwago/organism/flat.py`; `py_compile` прошёл до прогонов; прогоны выполнены через `limited_run.py` с пиками `4.60–4.70 ГБ`.

## 72. P3: пустые history-слоты dendritic readout (27.11.2026)

### Контракт и правка

`_language_token_components()` подавал `syntax_query` сразу во все отсутствующие лаги `v_prev2/v_prev1/v_cur`, дополнительно передавая тот же query в отдельном `q_vec`. Эти позиции означают историю response, поэтому при пустом prefix исторических токенов нет. Теперь отсутствующие слоты равны нулю; только `v_cur` при самом первом токене использует `syntax_query`. При prefix длины 1 или 2 более старые пропущенные позиции также нулевые. Это не специальный BOS и не новый persistent state.

### Парная проверка

На одном seed и одном состоянии fresh baseline остался тем же: first-target rank `44 235`, NLL `10.8260927200317`, top token `hypot`, period rank `7 689`. В парном one-pair same-state обучении совпали first-target rank до/после (`44 235 → 19`), ΔNLL `−0.146489`, period rank `1`, period-feature cosine `0.847673` и mesh update norm `0.001136`. Нулевой padding исправляет смысл входного контракта, но в этих измерениях не изменил поведение.

Артефакты: `runs/mesh_contextual_v2_p3_zero_readout_pad_baseline_20261127.json/.log` и `runs/mesh_contextual_v2_p3_zero_readout_pad_trained_20261127.json/.log`. Оба запуска прошли через `tools/limited_run.py`, код завершения 0, пиковая память `4.59/4.66 ГБ`; `py_compile` прошёл. Полный pytest и free-run acceptance не запускались. Следующая диагностика должна измерить причинный вклад `readout_context`, TDR и эпизодического/CA3 контекста в mesh pattern на одном фиксированном состоянии; одних норм контекста недостаточно.

## 73. P1: source-isolated mesh-context ablation (27.11.2026)

### Диагностическая проводка

В `_language_token_components()` добавлена read-only телеметрия для количества эпизодических/TDR-кандидатов и состояния CA3: `trace_status`, `pole_idx`, наличие cue и norm. Поддержан `ablation["ca3"]`, который отключает только апикальный hippocampal cue. Обычный runtime не меняется без явного абляционного флага. Расширенный P3 probe сравнивает mesh-only, readout-only, TDR-only, episodic-only, CA3-only и полный доступный контекст; каждый rollout запускается внутри `evaluation_context()` с восстановлением динамического состояния и RNG.

### Валидный парный результат

Первые source-probe варианты с `training_modules=["spiking"]` не использовались для вывода о памяти: они вообще не обучали `dendritic` или `hippocampus`. Исправленный прогон включал все три модуля. Без checkpoint Dolly line 3 обучает организм; line 4 оценивается на 8 teacher-forced позициях, held-out target ID не добавлялись в readout bank. Обучено 34 response/EOS targets; зарегистрированы одна hippocampal episode, один dendritic pair и одна уникальная CA3 trace без конфликтов. Output vocabulary — `50 257`, readout-context bank — 25 столбцов.

Readout-only изменил mesh pattern относительно mesh-only (mean cosine `0.977173`, L2 `1.0199`), но первый target rank ухудшился `40 267 → 40 277`; mean NLL `10.791785 → 10.791738`, top-1/top-5 `0/8`. TDR-only дал cosine `0.977129`, L2 `1.0249`, rank первого target `40 234`, mean NLL `10.791706`, TDR address recall `2/8`, top-1/top-5 `0/8`. Episodic-only был активен: `supported_previous_tick`, 16 token candidates; pattern cosine `0.977149`, L2 `1.0258`, rank первого target `40 263`, mean NLL `10.791727`, top-1/top-5 `0/8`. All-context сдвинул первый target до rank `40 022`, mean NLL `10.791726`, но top-1/top-5 всё ещё `0/8`. Эти каналы достигают mesh и меняют pattern, но их полезный выбор токена не подтверждён.

CA3 trace не отсутствует: pole count `1`, trace row `1`, trace unique. При `apical_feedback_enabled=True` обучающий prompt разрешил pole `0` с raw/prepared cosine `1.0` и unique trace. Строка 4 Dolly, первоначально принятая за held-out paraphrase, на самом деле является вопросом Alice про дочерей; её cosine `0.38105/0.35767` нельзя трактовать как провал на переформулировке. Исправленный retrieval-разбор на отдельных camel-вопросах приведён в §74. Этот source-isolated прогон измерял teacher-forced позиции и не доказывает свободную генерацию или пользу CA3 cue для ответа.

Артефакт валидного прогона: `runs/mesh_contextual_v2_p3_context_sources_matchdiag_20261127.json/.log`; два ранних spiking-only отчёта сохранены как предварительные, но непригодны для memory conclusions. Расширенный probe — `tools/probes/mesh_contextual_v2_p3_context_ablation.py`. Прогон завершился кодом 0 через `tools/limited_run.py`, peak `4.96 ГБ` при cap `6.59 ГБ`; `py_compile` прошёл. Pytest и free-run генерация не запускались. Следующая работа — измерить CA3 cleanup score/SDR overlap на паре до softening gate и решить, как химию и уверенность использовать для постепенной pattern completion без фиктивного снижения порога.

### Исправление интерпретации §73: corpus line 4 не был парафразом (27.11.2026)

В §73 corpus line 4 был описан как held-out paraphrase, но это выборочная ошибка: его prompt — вопрос Alice про имена дочерей. Значения raw/prepared cosine `0.38105/0.35767` относятся к unrelated query и не свидетельствуют о провале CA3 на переформулированном camel-вопросе. Вывод о слабом pattern completion на парафразе снят; teacher-forced rank/NLL на этом unrelated примере остаются лишь тестом переноса на чужую тему.

## 74. CA3 cleanup score и SDR pattern completion

### Метод

Один episode обучен штатным scope `spiking+dendritic+hippocampus`: зарегистрированы одна hippocampal episode и одна unique CA3 trace. Без декодирования ответа probe измеряет raw cosine, IDF-взвешенный SDR drive/overlap, CA3 cleanup score, acceptance cleanup (`0.12`), clause admission (`0.25`) и конечное апикальное разрешение (`0.985`). Три позитивных переформулировки и два разных контроля сравниваются с тем же единственным полюсом; веса и пороги не меняются.

### Результат

Точный обучающий запрос: raw cosine `0.9974`, SDR drive `0.5910`, cleanup score `0.9709`; полюс принят, trace unique, cue доступен. Три парафраза о выживании без воды также завершили pattern completion: пары `(cosine, SDR, cleanup)` равны `(0.8924, 0.6322, 0.9353)`, `(0.6488, 0.5614, 0.7457)`, `(0.4886, 0.3127, 0.4905)`; все три приняли тот же уникальный полюс.

Связанный, но более широкий запрос `What helps camels find water in a desert?` тоже прошёл (`0.4399`, `0.2932`, `0.4492`). Это показывает ассоциативное распространение, но не доказывает, что оно отвечает на исходное намерение правильно: свободная генерация и проверка содержания не проводились. Corpus-heldout Alice-вопрос имел cosine `0.3531`, нулевой SDR overlap и score `0.1139`, поэтому runtime подавил его ниже порога `0.12`; финальный apical cue отсутствовал. Контроль про Францию имел raw cosine `0`, случайное SDR overlap с drive `0.0394` было занулено cosine-gate, cleanup score остался `0`, cue отсутствовал. Это подтверждает, что одного SDR-пересечения недостаточно для извлечения.

Исправлено имя контрольного запроса в probe: corpus line 4 не является парафразом. Добавлен `tools/probes/ca3_pattern_completion_probe.py`; артефакт — `runs/ca3_pattern_completion_20261127.json/.log`. Прогон завершился кодом 0 через `tools/limited_run.py`, peak `4.80 ГБ` при cap `6.47 ГБ`; `py_compile` прошёл. Вывод ограничен одним записанным эпизодом и семью запросами без генерации. Предложенный тогда free-run on/off выполнен и описан в §75.

## 75. CA3 apical cue в свободной генерации: парный on/off (27.11.2026)

### Метод

`assistant.chat()` вызван обычным v20-маршрутом на свежем организме без чекпоинта. Перед генерацией обучена одна и та же Dolly-пара из строки 3 (`34` target tokens, `1` dendritic pair, `1` hippocampal episode, `1` unique CA3 trace). Для каждого из четырёх prompt выполнены два независимых read-only rollout с восстановлением динамического состояния и RNG: `apical_feedback_enabled=True/False`. Бюджет — 16 токенов; это диагностический предел, не требование к длине. Сохранялись полный текст, `token_evidence_trace`, top-5 mesh-token вероятностей, ранг train target, TVD распределений on/off и cosine спайкового mesh activity. EOS/grounding записаны как телеметрия, не как приёмочный фильтр.

### Результат

Апикальный cue реально дошёл до mesh на exact, paraphrase и related prompt: соответственно `2/2`, `3/3`, `3/3` декодированных шагов имели `trace_status=unique` и `ca3_norm≈1`. При выключении cue все эти шаги имели нулевой CA3-вклад; unrelated France-query не разрешил trace и не имел cue ни в одном режиме. Значит, путь retrieval→mesh существует, а отрицательный результат не вызван отсутствием эпизода или отключённым флагом.

При этом текст и mesh top-1 последовательность совпали on/off во всех `4/4` случаях. Exact query выдал `periods.` вместо начала train-ответа `Camels…`; первый train token `Camels` имел rank `23` в обоих режимах. Парафраз дал `for long.`, related query — `. time.`, unrelated query — `energy with.`. Все четыре rollout завершились `sentence_boundary_control` через выбранную пунктуацию после `2–3` токенов; сгенерированные ответы не дают полезного ответа. Passive grounding был false, но он генерацию не блокировал.

CA3 слегка сдвигал внутренний сигнал, но в этих коротких свободных rollout не менял выбранный токен: максимальный TVD по позициям `8.59×10⁻⁶`; на первом точном шаге TVD `5.03×10⁻⁷`, rank `Camels` не сдвинулся. Cosine mesh activity on/off был `0.9980–1.0` на шагах с cue и `1.0` без cue. Последующая полная teacher-forced трасса (§76) показывает некоторые сдвиги рангов на поздних позициях; поэтому точный вывод §75 ограничен: апикальный cue не спасает старт и не меняет короткий free-run, но его эффект на полный ответ надо оценивать по золотому префиксу отдельно. Порог менять оснований нет.

### Следующий диагностический узел

Не ослаблять CA3 threshold и не менять terminal control на основании этих данных. На точном запросе первый gold BPE token имеет rank `23`, а выбранная пунктуация закрывает генерацию через два токена. В production beam path это условие `is_end_punct and len(next_role_ids) >= 2`, затем `finish_reason="sentence_boundary_control"` (`ziwago/organism/flat.py:2995-2999`); это остановка после выбранной пунктуации, а не quality/grounding reject. Сравнение из одной стартовой точки выполнено в §76: стартовое распределение одинаково в free-run и teacher-forced, а teacher forcing тоже не выводит gold token в top-1 после одной записи. Следующий шаг — измерить разделимость позиционных mesh-признаков и влияние нескольких входных вариаций одной записи, не меняя пороги и критерий остановки.

Артефакты: `tools/probes/ca3_free_run_ablation_probe.py`, `runs/ca3_free_run_ablation_20261127.json`, `runs/ca3_free_run_ablation_20261127.log`, `runs/ca3_free_run_ablation_detail_20261127.log`. Оба прогона завершились с кодом `0` через `tools/limited_run.py` (`5.06/5.07 ГБ` peak; лимиты `5.86/6.11 ГБ`); detail-run занял `103.8 с`. `py_compile` прошёл; pytest не запускался.

## 76. Свободный старт против golden-prefix из того же chat-state (27.11.2026)

### Метод

На новом экземпляре v20 без checkpoint собран один и тот же Dolly pair из строки 3. Сначала измерен fresh baseline, затем обучены `spiking+dendritic+hippocampus` на одной паре (`34` input+target tokens; response — `24` BPE tokens плюс EOS). Для каждого состояния внутри настоящего `assistant.chat()` сохранены query vector и branch snapshot прямо перед первым вызовом `_language_token_distribution`; затем из этого же snapshot продолжен полный golden-prefix trace. Это устраняет расхождение прежнего независимого harness `tools/probes/ca3_start_token_diagnostic.py`: его первый top-1 был `hyd`, поэтому его rank-метрики не используются как сравнение с ordinary chat.

### Результат

Начальная точка выровнена: CA3 on, position 0 free-run и teacher-forced имеют одного победителя `periods`, gold token ` Cam` rank `23`, probability TVD `5.28×10⁻¹¹`. При CA3 off TVD `5.46×10⁻¹¹` и тот же rank/победитель. Значит, первая ошибка возникает до любого собственного токена — prefix drift не может объяснить её источник.

Однопарное обучение действительно изменило веса и gold ranking: до тренировки first-token rank `37 284`, median rank по 24 target-позициям `22 612.5`; после — rank `23`, median `15.0`, но gold top-1 hits `0/24` и top-5 hits `3/24`. CA3-off после тренировки также имеет first rank `23`, поэтому этот большой сдвиг не вызван apical cue. CA3 on/off одинаковы на старте; по золотому префиксу rank или top-1 разошлись на `10/24` позиций, а median rank был `15.0` против `18.0`. Это небольшой поздний эффект памяти, не решение старта. В обоих free-run exact результат тот же `periods.` (2 tokens, `sentence_boundary_control`). Даже при золотом первом BPE-piece ` Cam` teacher-forced top-1 следующего токена — `.`, тогда как ожидаемый `els` имеет rank `20`: пунктуационная остановка не единственная причина ошибки, модель плохо выбирает последовательность и при правильном префиксе.

Состояние mesh не мёртвое: при обучении `spiking_token_updates=25/25`, `spiking_feature_nonzero_tokens=25/25`, `spiking_neural_spike_tokens=25/25`, time-resolved credit прошёл по `100` tick events. Обновления и ранги — `runs/ca3_chat_aligned_teacher_forcing_20261127.json`, поля `training.*` и `teacher_forced.*`; код кредитования — `ziwago/organism/flat.py:2361-2372`, `ziwago/cortex/spiking_language.py:145-225`. Выход всё ещё почти равномерный по словарю 50 257: entropy около `10.8249` против `ln(50 257)=10.824905`, топ-1 вероятность около `2.39×10⁻⁵` против uniform `1.99×10⁻⁵`. Это согласуется с сильным сдвигом rank при слабой уверенности/разделимости.

### Вывод и следующий шаг

Диагноз «не учится вообще» неверен: одна пара сдвинула правильный первый токен с rank `37 284` на `23`. Но диагностика также не подтверждает готовый декодер: ни одна target-позиция не стала top-1, а свободный rollout выбирает точку после двух токенов. CA3 retrieval работает, однако стартовый decoder distribution и позиционная разделимость остаются слабыми. Следующий узкий шаг — проверить, отличает ли обучаемый mesh позиции начала/середины/конца и сохраняет ли улучшение при нескольких смысловых вариациях одного факта; не увеличивать эпохи на одной поверхности.

Артефакты: `tools/probes/ca3_chat_aligned_teacher_forcing.py`, `runs/ca3_chat_aligned_teacher_forcing_20261127.json`, `runs/ca3_chat_aligned_teacher_forcing_baseline_20261127.log`. Прогон завершился кодом `0` через `tools/limited_run.py`; elapsed `118.4 с`, peak `5.09 ГБ` при cap `6.47 ГБ`. `py_compile` прошёл; pytest не запускался.

## 77. Разделимость mesh по позиции и перенос между формулировками (27.11.2026)

### Метод и контроль

На двух свежих организмах v20 с одним seed сравнивались два способа предъявить тот же факт о верблюдах: три повторения одной исходной пары и три разные формулировки из microset. Оба режима обучали `spiking+dendritic+hippocampus`. До baseline в обоих организмах были созданы одинаковые `48` адресных колонок для объединённого набора целевых токенов, включая EOS. Fresh baseline совпал точно: первый gold rank `34 033` на знакомом запросе и `42 014` на новой формулировке; медианные ранги `30 681` и `26 106`. Это подтверждает одинаковый старт сравниваемых режимов.

Для каждого режима и запроса обычный `chat()` сохранял исходный query и динамический snapshot перед первым mesh-вызовом. Полный gold response (`23` BPE-позиции плюс EOS, всего `24` target positions) затем проигрывался из того же snapshot. Записаны ранги/энтропия и попарные cosine между spike features и `synaptic_mesh.population_state` для начала, середины, предпунктуационной позиции, пунктуации и EOS. Проверялись знакомая поверхность и новая формулировка `Why do camels last so long during dry periods?`. Это один факт и один seed, не тест общей генерализации.

Первый запуск этого зонда **superseded**: режимы инициализировали разное число readout target columns, что конфаундило ранги. Его результат не используется. В контролируемом повторе набор колонок выровнен до baseline.

### Результаты

Три повтора одной поверхности обучили `99` input+target BPE (`69` target BPE; `72/72` spiking updates со спайками). Три варианта обучили `94` input+target BPE (`62` target BPE; `65/65` spiking updates со спайками). Объём близок, но не равен, поэтому различие нельзя приписать только разнообразию формулировок.

После повторов первый gold rank стал `19` на знакомом запросе и `23` на новой формулировке; медиана по 24 целевым позициям — `13.0` и `11.5`. После трёх вариантов первый rank был `47` на обоих запросах, медиана — `38.5` и `36.0`. Top-1 hits — `2/24` в обоих режимах; top-5 — `5/24` и `8/24` после повторов против `6/24` и `6/24` после вариантов. Fresh baseline ранги были идентичны между arm, так что это не объясняется разным начальным readout.

Поверхностные повторы лучше ранжировали конкретный target response в этом опыте. Варианты не дали ожидаемого преимущества на новом запросе; их EOS rank был `2`, что само по себе не означает полезного содержательного ответа. Во всех четырёх посттренировочных свободных генерациях победителем старта была точка, ответ получился `..`, а остановка — `sentence_boundary_control` после двух токенов. Средняя энтропия оставалась около `10.8248` при максимуме `ln(50 257)=10.8249`: распределение по словарю по-прежнему почти плоское.

Сходство признаков между позициями изменялось неравномерно. На новой формулировке после повторов cosine feature `start→middle/punctuation/EOS` равнялись `0.782/0.791/0.722`, mesh-state — `0.715/0.744/0.754`; после вариантов соответствующие значения были `0.893/0.893/0.917` и `0.717/0.755/0.732`. Это подтверждает изменение динамических паттернов по позициям, но не доказывает, что mesh кодирует переносимую абстрактную метку позиции: cosine также зависит от поверхности токенов и префикса. Единый рост или падение similarity не наблюдается.

### Вывод и следующий шаг

Сеть обучается, и повтор одного ответа в этой паре сильнее сдвинул ранжирование соответствующей последовательности. Однако ни один arm не получил полезной свободной генерации или уверенного распределения; разнообразие само по себе качество не спасло. Не увеличивать эпохи на тех же примерах и не менять stop rule. Проверка нескольких параллельных gold-последовательностей выполнена в §78; последующая атрибуция логитов и credit — в §79.

Артефакты: `tools/probes/mesh_positional_variation_probe.py`, `runs/mesh_positional_variation_controlled_20261127.json`, `runs/mesh_positional_variation_controlled_20261127.log`. Контролируемый прогон завершился кодом `0` через `tools/limited_run.py` за `9.2 мин`; peak `5.12 ГБ` при cap `6.50 ГБ`. `py_compile` прошёл; pytest не запускался.

## 78. Межфразовая проверка смысловых фаз из одного chat-start (27.11.2026)

### Метод

На свежем v20 без checkpoint обучены три имеющиеся вариации факта о верблюдах (`spiking+dendritic+hippocampus`; `94` input+target BPE, `65/65` spiking updates/spikes, три записанные hippocampal episodes). Для одного и того же обычного запроса `Why can camels survive for long without water?` зонд захватил начальные query/state в настоящем `chat()`. Из одного snapshot проиграны три **новые** gold-формулировки, каждая с одинаковыми смысловыми фазами и порядком: энергетический резерв из жира горба → экономия воды → две границы предложений → EOS. Между трассами состояние восстанавливалось к одному snapshot. Аналогичная серия снята до обучения.

Для каждой фразы метки energy/water привязаны к предложениям, а не к абсолютному номеру BPE. Для фаз усреднены spiking features и `synaptic_mesh.population_state`; рассчитаны cosine внутри одной фазы между тремя ответами и между energy- и water-фазами. Это геометрическая диагностика, не обученный классификатор позиции.

### Результат

До обучения межфразовое сходство одинаковой content-фазы было выше сходства energy↔water: `0.9545` против `0.8562` для spike features и `0.9531` против `0.8805` для mesh-state. После обучения одинаковые фазы стали ещё более похожи (`0.9937` / `0.9842`), но сблизились и разные фазы (`0.9683` / `0.9467`). Положительный margin сузился с `0.0983` до `0.0253` для features и с `0.0726` до `0.0375` для mesh-state. Следовательно, ответы имеют общий фазовый сигнал, но после обучения сильнее схлопываются к общей траектории; устойчивого разделения energy и water не видно. Вывод ограничен тремя фразами, одним запросом и одним seed.

На всех трёх gold-трассах после обучения оба sentence-final punctuation target имели rank `1`; EOS rank был `3`, `2`, `3`. Первые содержательные target tokens имели ранги `47`, `13 802`, `49 426`, а медианные ранги energy/water-фаз сильно различались между ответами. Свободный `chat()` до обучения выдал восемь случайных-looking токенов; после — `..` за два токена и `sentence_boundary_control`. Средняя entropy gold-трасс до и после оставалась около `ln(50 257)`. Это сильный сигнал о предпочтении границ/пунктуации при слабом выборе содержания, но сам по себе он не указывает, какой именно обучающий credit или путь создаёт смещение.

### Вывод и следующий шаг

Позиционные представления отличаются, но их разделимость нельзя считать подтверждённой: один и тот же запрос и общая форма ответов дают высокий cosine для обеих смысловых фаз, а после обучения разница между фазами уменьшилась. Пунктуация действительно ранжируется выше лексического содержания; свободная генерация остаётся неполезной. Атрибуция full-vocabulary logit и локальных update norms выполнена в §79. Никакой punctuation mask или нового stop rule не вводилось.

Артефакты: `tools/probes/mesh_semantic_phase_alignment.py`, `runs/mesh_semantic_phase_alignment_20261127.json`, `runs/mesh_semantic_phase_alignment_20261127.log`. Прогон завершился кодом `0` через `tools/limited_run.py` за `4.4 мин`; peak `5.13 ГБ` при cap `6.05 ГБ`. `py_compile` прошёл; pytest не запускался.

## 79. Источник перекоса content против границ в локальном обучении (27.11.2026)

### Метод

Повторён §78 с read-only монитором вокруг production training calls: до `spiking_language_loop.learn()` сохранены уже рассчитанные полные mesh logits, а после него — возвращённые нормы локальных обновлений. Обёртка не пересчитывает logits и не меняет аргументы `learn()`. Сравнены gold target logit/rank/отрыв от top-1 до и после той же тренировки. Сводный training telemetry совпал с §78 (`65` target updates, `65` spike events, mesh update sum `0.020759`), то есть монитор не изменил траекторию обучения.

### Результат

За три обучающих ответа было `58` content-target событий, `4` punctuation и `3` EOS; среди content было `46` уникальных поверхностей. Зависимость от повторяемости видна внутри content: `37` поверхностей с одной экспозицией имели медианный pre-update rank `35 198`; `6` поверхностей с двумя экспозициями — `3 464.5`; `3` поверхности с тремя экспозициями — `12`. Точка встречалась четыре раза. В pre-update mesh distribution медианный target rank был `25 143.5` для content, `10` для пунктуации и `12` для EOS. По четырём точкам rank последовательно изменялся `12 348 → 14 → 6 → 3`; EOS ranks — `35 931 → 12 → 7`. Повторяемые content surfaces тоже улучшаются: `energy` `46 040 → 12 → 7`, `water` `24 712 → 10 → 8`, `fat` `4 813 → 22 → 7`. Это один sequential microset, поэтому тренд показывает связь экспозиции с ранжированием, но не является независимой оценкой причинного эффекта частоты.

После обучения средний target-logit прирост был `+0.18` для energy-content и `+0.18` для water-content, против `+0.73` для punctuation и `+0.55` для EOS. Content target-minus-top1 gap в среднем ухудшился примерно на `0.50`–`0.52`; у пунктуации он улучшился на `0.0034`, и все шесть punctuation positions стали top-1. EOS поднялся до медианного rank `3`, но не стал top-1. Это согласуется со свободным выводом `..`: содержательные logits сдвигаются вверх, однако punctuation конкуренты растут быстрее.

Сами нормы обновлений показывают тот же разрыв по путям. Средний mesh update на событие: content `0.000255`, punctuation `0.000950` (≈`3.7×`), EOS `0.000718` (≈`2.8×`). Temporal-encoder update: `0.302`, `1.000`, `0.531`; apical-error norm: `0.0319`, `0.162`, `0.123`. При этом projector readout update per event почти одинаков (`0.209`, `0.215`, `0.219`), а spike count был выше на content событиях, чем на punctuation. Следовательно, разрыв не объясняется нулевым спайком или большей нормой projector-обновления на punctuation; различие возникает в temporal credit / eligibility и апикальном канале, но причинный вклад конкретного подмодуля этим замером не разделён.

Source audit `spiking_language.py` не обнаружил token-class ветки: все цели получают обычную full-vocabulary cross-entropy, `credit = weights @ error`, temporal-bin transpose, затем один и тот же путь apical/mesh eligibility. То есть измеренный перекос не захардкожен условием «если punctuation»; он возникает из частоты меток и различий активности/eligibility в соответствующих состояниях. Малый набор не позволяет отделить частотный эффект от фазовой геометрии.

### Следующий шаг

Канал учится; наблюдения согласуются с тем, что три записи дают мало повторов большинству лексических поверхностей, тогда как пунктуация часто повторяется в одинаковых фазах. Prompt-only контроль выполнен в §80: он отделяет вариацию входного вопроса от вариации выходной поверхности. Следующий эксперимент должен повторять ключевые content anchors через несколько разных ответов при контролируемой punctuation frequency, не раздувая число эпох одной и той же пары, затем повторить те же per-phase logit/credit метрики и свободный `chat()`. Это проверит частотную гипотезу; до него не добавлять пунктуационные маски и не менять stop rule.

Артефакты: `tools/probes/mesh_semantic_phase_alignment.py`, `runs/mesh_semantic_phase_credit_20261127.json`, `runs/mesh_semantic_phase_credit_20261127.log`. Прогон завершился кодом `0` через `tools/limited_run.py` за `4.3 мин`; peak `5.06 ГБ` при cap `6.52 ГБ`. `py_compile` и custom JSON assertions прошли; pytest не запускался.

## 80. Вариация вопроса при фиксированном целевом ответе (27.11.2026)

### Метод

Три семантически близких вопроса обучались на одной и той же исходной response-поверхности. Целевой бюджет совпадает с режимом `surface_repetition`: `23` response BPE × `3` примера = `69` target BPE; входные формулировки дали `32` BPE, всего `101` input+target BPE. Как и в предыдущих контролях, стартовый readout имел те же `48` target-columns. До и после обучения замерены familiar вопрос и held-out формулировка; каждая из трёх параллельных gold-ответных фаз проигрывалась из исходного состояния реального `chat()`.

### Результат

Обучение было активным: `72/72` spiking updates/spikes, `288` temporal credit ticks, три записанные эпизода, ноль physiology-blocked pairs. На знакомом prompt первый токен повторяемого ответа поднялся с rank `34 033` до `14`; на held-out prompt — с `42 014` до `17`. Это перенос одного заученного response на новую формулировку вопроса. Однако два альтернативных gold-ответа оставались с первыми ranks `9 750` и `40 697` на familiar prompt, `19 658` и `49 876` на held-out. Значит, улучшение относится к повторяемой выходной поверхности и не переносится на другие верные способы сформулировать то же знание.

Свободный вывод на обоих запросах всё ещё `..`, два токена, `sentence_boundary_control`. Для повторяемого ответа punctuation targets заняли rank `1`, а первый content target остался на rank `14/17`. После обучения межответные same-phase/energy↔water cosine margins были близки к нулю для features (`0.0034` familiar, `0.0115` held-out) и умеренными для mesh state (`0.0402` / `0.0400`). Это не даёт оснований считать позиционные коды независимыми от поверхности.

Вывод ограничен одним фактом и одним seed. Результат поддерживает различение «prompt mapping обучился» и «содержание обобщается»: входные вариации позволили выучить одну устойчивую цель, но генерация всё ещё не умеет выбрать её, а альтернативные ответы не освоены. Это согласуется с частотной гипотезой, но не доказывает, что frequency — единственная причина.

### Следующий шаг

Проверить лексические anchors: сохранить разные полные ответы, но повторить ключевые content targets (camel/hump/fat/energy/water) в разных синтаксических вариантах; оставить одинаковую sentence-boundary схему во всех примерах. Измерить ranks и per-event credit по content/punctuation/EOS плюс обычный free-run. Не увеличивать эпохи одной поверхности и не ослаблять punctuation stop.


## 81. Повтор ключевых content anchors при разных полных ответах (27.11.2026)

### Метод

На свежем организме без checkpoint обучены три разных вопроса и три отличающихся ответа об одном факте. Каждый ответ содержит две sentence-boundary позиции. Общий входной бюджет составил `32` BPE, целевой — `60` BPE; все токены `Camels`, `fat`, `humps`, `energy`, `water` встречаются в обучающих ответах по три раза (у `Camels` и `humps` каждый поверхностный BPE-piece встречается трижды). Readout target columns выровнены по объединению предыдущего microset и новых ответов (`56` колонок, включая EOS). После обучения измерены три held-out gold-ответа с одного production `chat()` старта для familiar и held-out prompt; сохранён также обычный free-run.

### Результат

Обучение было активно: `63/63` token updates, ненулевых spike features и спайковых событий; `252` temporal-credit ticks, суммарная mesh update norm `0.03284`, три записанных hippocampal episodes, `0` physiology-blocked pairs. Каждый из трёх примеров передал локальные content/punctuation/EOS цели.

У знакомого вопроса первый BPE обученного ответа с началом `Camels` изменился с rank `33 951` до `13`; на held-out формулировке — `42 010 → 10`. Два ответа с другими начальными поверхностями не получили сопоставимого улучшения: их familiar ranks изменились `10 115 → 18 937` и `47 186 → 49 654`; held-out — `14 508 → 8 392` и `49 058 → 49 038`. Для варианта `Camels` медианный rank полного gold-ответа стал `11`/`10`, но у альтернатив — `19`/`17` и `22 867`/`13 338`. Повторяемые `energy` и `water` заметно поднялись на своих поздних позициях; это не перенеслось на новые начала ответов. Sentence-final punctuation targets в gold-трассах ранжировались первыми, EOS оставался ниже них.

Обычный free-run на familiar и held-out prompt выдал `..` за два токена и завершился `sentence_boundary_control`. Средняя локальная mesh update norm была `0.000471` на content event и `0.001094` на punctuation event (примерно `2.3×`); эта разница сохраняется при ненулевой content-активности и не объясняется отсутствием спайков. Результат подтверждает обучение повторяемых поверхностей, но не полезную генерацию и не причинный эффект частоты отдельно от позиции.

### Вывод и следующий шаг

Эксперимент всё ещё смешивает две причины: content anchors повторялись, но начальная BPE-последовательность `Camels` также повторялась во всех трёх ответах; альтернативные начала были представлены иначе. Следующий контроль — сбалансировать несколько различных начальных BPE-последовательностей, повторив каждую одинаковое число раз в разных полных ответах при одинаковом количестве sentence boundaries. Сравнить ранги всех открытий на позиции 0, локальный credit и обычный free-run. Это проверит, переносится ли эффект повторяемости на конкурирующие начала; не вводить punctuation mask и не менять stop rule.

Артефакты: `tools/probes/mesh_content_anchor_variation.py`, `runs/mesh_content_anchor_variation_20261127.json`, `runs/mesh_content_anchor_variation_20261127.log`. Прогон завершился кодом `0` через `tools/limited_run.py` за `333.9 с`; peak `5.14 ГБ` при cap `6.66 ГБ`. `py_compile` и JSON-assertions прошли; pytest не запускался.

## 82. Сбалансированные начальные BPE не снимают boundary-first выбор (27.11.2026)

### Метод

На новом организме без checkpoint обучены шесть коротких ответов, перемешанных по трём разным началам: `Camels`, `Hump`, `Fat`. Их первые BPE (` Cam`, ` H`, ` Fat`) предъявлены ровно по два раза каждый; в каждом ответе ровно две sentence-boundary позиции. Бюджет: `61` prompt BPE, `76` target BPE, `71` общая readout target columns с включёнными gold-ответами и EOS. Сравнивались familiar и held-out вопросы и те же три gold-ответа из одного production `chat()` старта.

### Результат

Все `82/82` token updates имели спайки, ненулевые features и time-resolved mesh credit; зарегистрированы `328` mesh ticks, шесть hippocampal episodes, `0` physiology-blocked pairs. До обучения top-1 первой позиции был `Wonder`; после он стал `.` для обоих запросов. При этом ранги трёх сбалансированных gold openings после обучения почти совпали: familiar `[11, 13, 12]`, held-out `[11, 13, 12]`; до обучения они были `[34 019, 10 598, 47 125]` и `[41 991, 14 505, 49 053]`. Значит, повторяемость каждого начального BPE выравнивает ранжирование альтернатив, но не делает ни один из них победителем.

На всех шести teacher-forced ответах точки имели rank `1` на обеих границах, EOS — ranks `2–5`; после обучения обычный `chat()` снова выдал `..` за два токена. До обучения он выдавал случайную последовательность из восьми токенов. Поэтому точка уже побеждает в первом mesh decoder distribution; `sentence_boundary_control` только завершает генерацию после двух выбранных точек и не объясняет первый неверный выбор.

Атрибуция показывает примерно одинаковую readout update norm на событие (`0.212` content, `0.215` punctuation), но temporal encoder update на punctuation в `2.96×` выше (`2.033` против `0.688`), mesh update в `3.61×` (`0.003220` против `0.000892`), apical error norm в `4.71×` (`0.801` против `0.170`). Средний spike count, напротив, выше на content (`875` против `770`). Сами обучающие ответы содержали `12` точек, а каждый отдельный стартовый BPE — две экспозиции. В исходном `spiking_language.py` нет ветки по классу токена: используется общая full-vocabulary cross-entropy; различия проходят через состояние, temporal eligibility и апикальный путь.

### Вывод и следующий шаг

Баланс начал объясняет прежний перекос между `Camels` и альтернативными начальными словами, но не boundary-first free-run. Сигнал локализован уже в mesh distribution, а сильнейшие различия update norms лежат в temporal/mesh/apical credit, не в базовой норме projector-update. Следующий узкий шаг — на одном зафиксированном post-training `chat()` start отключать по одному readout, TDR, hippocampal, CA3 и BA44 контексты, каждый раз восстанавливая одинаковое динамическое состояние. Сохранять top-1 и logit/rank для `.`, ` Cam`, ` H`, ` Fat`. Если ни одна входная абляция не меняет победителя, исследовать temporal eligibility/позиционное схлопывание; не вводить пунктуационную маску и не менять terminal rule.

Артефакты: `tools/probes/mesh_balanced_openers_probe.py`, `runs/mesh_balanced_openers_20261127.json`, `runs/mesh_balanced_openers_20261127.log`. Прогон завершился кодом `0` через `tools/limited_run.py` за `6.6 мин`; peak `5.14 ГБ` при cap `6.37 ГБ`. `py_compile` и JSON-assertions прошли; pytest не запускался.

## 83. Контекстные каналы не являются причиной первой точки (27.11.2026)

### Метод

После того же spiking-only обучения шесть вариантов и один factual microset сохранены в состоянии реального `assistant.chat()`. Каждый запрос переигран из одного и того же dynamic snapshot и RNG при семи одиночных абляциях: TDR, readout, hippocampal Pool C, CA3, BA44, chemistry и полный mesh-only режим. Для всех условий зафиксирован `dwell_value_signal` обычного full-прохода, то есть одинаковые четыре тика; replay полного режима должен совпасть с первым токеном ordinary chat. Проверены familiar и held-out prompt.

### Результат

Проверка replay прошла для обоих запросов: full-condition winner совпал с ordinary `chat()`; число dwell-тиков было `4` во всех условиях. В обычном режиме `.` имела rank `1`, а BPE `Cam/Hump/Fat` — `11/13/12`. Отключение по отдельности TDR, readout, CA3, BA44 и hippocampal Pool C не изменило эти ranks. Отключение всей совокупности контекстов одновременно с chemistry (`mesh_only`) сохранило `.` на rank `1`; openings остались около `11–14`.

На первом токене hippocampal retrieval не дал голос: `episodic_status="no_recall"`, `episodic_norm=0`, `pool_c_selected=0`, хотя при обучении было сохранено шесть episodes. Причина отсутствия recall не определена этой абляцией: CA3 из readout имела unique trace и resonance `1.0`, но её отключение тоже не меняло ranks. BA44 syntax context был ненулевым, однако его абляция не меняла ранжирование.

Из всех одиночных условий chemistry сдвинула logit точки сильнее других: `2.30236 → 2.15876` на familiar prompt и `2.29781 → 2.25905` на held-out. Она уменьшила перевес точки, но не изменила победителя. Совместное отключение каналов дало тот же выбор, что и отключение химии: значит, в этом стартовом состоянии сумма внешних контекстов не перекрывает внутреннюю mesh-decoder тенденцию.

### Вывод и следующий шаг

Первая точка возникает внутри решения mesh, а не из `sentence_boundary_control`: terminal rule только останавливает ответ после уже выбранных punctuation. Ни один из измеренных контекстных входов её не вызывает. Отдельный hippocampal token voice на этом старте отсутствовал (`no_recall`/Pool C `0`); это самостоятельный разрыв, но не причина точки. Далее факторизован сам mesh output decoder — см. §84.

Артефакты: `tools/probes/mesh_start_context_ablation.py`, `runs/mesh_start_context_ablation_20261127.json`, `runs/mesh_start_context_ablation_combined_20261127.json` и их `.log`. Оба запуска под `tools/limited_run.py` завершились кодом `0` (`4.1/4.2 мин`, пики `5.17/5.19 ГБ` при caps `6.48/6.55 ГБ`). Full replay совпал с production chat; dwell зафиксирован на четырёх тиках. `py_compile` и JSON assertions прошли; pytest не запускался.

## 84. Причина boundary-first — обучение output projector (27.11.2026)

### Метод

На свежем организме повторён тот же шестипарный, balanced-opener набор и только `training_modules=["spiking"]`. До и после обучения сохранены реальные first-step mesh feature vectors `f` и output projector `W` размера `[512, 50 257]`. Рассчитаны четыре контрфактические композиции: `f_before×W_before`, `f_before×W_after`, `f_after×W_before`, `f_after×W_after`. Первая и последняя сравниваются с logits из production `_language_token_distribution`; максимальная абсолютная ошибка реконструкции в обеих была `0.0`.

### Результат

Training активировал `82/82` spiking updates/spikes/nonzero features/time-resolved credits (`328` mesh ticks), но не записывал hippocampal episodes. В обоих запросах observed first-step winner изменился `Wonder → .`.

Контрфактические композиции локализуют изменение:

| Состояние | Familiar: top-1 / ranks `./Cam/Hump/Fat` | Held-out: top-1 / ranks `./Cam/Hump/Fat` |
|---|---|---|
| `f_before × W_before` | `Wonder`; `11 860 / 34 019 / 10 598 / 47 125` | `Wonder`; `15 781 / 41 991 / 14 505 / 49 053` |
| `f_before × W_after` | `.`; `1 / 11 / 14 / 12` | `.`; `1 / 11 / 14 / 12` |
| `f_after × W_before` | ` landed`; `22 869 / 45 523 / 13 289 / 49 223` | `Wonder`; `10 922 / 47 717 / 19 761 / 49 889` |
| `f_after × W_after` | `.`; `1 / 11 / 14 / 13` | `.`; `1 / 11 / 12 / 13` |

Значит, projector weight update сам по себе достаточен, чтобы превратить первый mesh winner в точку; изменившееся SNN feature при старом projector этого не делает. Полная projector delta norm была `3.954`. Delta norm столбца `.` составила `2.420`, против `0.569` для ` Cam`, `0.415` для ` H`, `0.434` для ` Fat`. В train microset было `12` пунктуационных target events и по `2` появления каждого из трёх начальных BPE. `spiking_language.py` обновляет `w_projector` локальной outer-product ошибкой после full-vocabulary softmax, без per-output column homeostasis/частотной нормализации. Это объясняет смещение в данном наборе; один seed и один факт не доказывают его величину на полном корпусе.

### Вывод и следующий шаг

Сейчас главный локальный дефект не в отсутствии спайков, памяти или контекстной проводки: **обученный output projector переносит boundary-class усиление в начальный mesh state**. Не надо маскировать точку после декодирования и не надо ослаблять stop rule. Следующее изменение следует делать внутри decoder plasticity: исследовать локальную output-column homeostasis/конкуренцию или обучаемое разделение onset-versus-boundary представлений, затем повторить ту же факторизацию и ordinary free-run. Любой вариант должен сохранять одну mesh logit систему без отдельного punctuation gate; текущая гипотеза пока не внедрена в production.

Артефакты: `tools/probes/mesh_spiking_readout_factorization.py`, `runs/mesh_spiking_readout_factorization_20261127.json`, `runs/mesh_spiking_readout_factorization_retry3_20261127.log`. Валидный прогон — код `0`, `4.0 мин`, peak `5.40 ГБ` при cap `6.78 ГБ`; feature×projector точно воспроизвёл production logits. Два предыдущих instrumented прогона завершались Windows code `4294967295` во время обучения при пиках `4.81/4.96 ГБ` ниже лимита и без отчёта; их данные не используются. После отказа от CUDA RNG инициализации у CPU-организма повтор завершился штатно. `py_compile` и JSON assertions прошли; pytest не запускался.
## 85. Output-column norm homeostasis: масштаб влияет, общая нормировка повреждает границы (27.11.2026)

### Проверки

На том же свежем seed и balanced microset повторено обучение spiking-only: 82/82 обновления сопровождались спайками, получено 328 temporal mesh ticks. Сняты нормы output-колонок до и после обучения. Проведены два постфактум counterfactual, не меняющие production-модель: (1) каждый выходной столбец возвращён к собственной исходной L2-норме; (2) такая нормировка отдельно применена внутри каждого из четырёх временных срезов проектора по 128 признаков.

Отдельно проверена probe-only пластичность: потенциация текущего target-столбца ослаблялась одинаковым для всех токенов коэффициентом 1/sqrt(число успешных target-обновлений). Она не меняла mesh/apical credit, отрицательные ошибки остальных столбцов или production-код.

### Результат

Без homeostasis норма колонки точки выросла 0.0224 → 2.4214 (108.0×), тогда как Camels выросла 25.2×, Hump — 19.4×, Fat — 19.7×. Рост точки присутствовал во всех временных срезах: 99.7×–124.0×; одного отдельного «плохого» temporal bin нет.

| Режим | Familiar start | Held-out start | Gold boundary median rank | EOS median rank |
|---|---|---|---:|---:|
| Обученный projector | точка rank 1 | точка rank 1 | 1 / 1 | 2 / 2 |
| Общая нормировка колонок к pre-train L2 | in; точка rank 12 | fuels; точка rank 16 | 5 / 6 | 24 / 21 |
| Нормировка каждого temporal bin | draw; точка rank 18 | draw; точка rank 9 | 10 / 11 | 29 / 29 |

Обе статические нормировки убрали стартовую победу точки, но не выбрали правильный target надёжно и ослабили точку на gold-границах и EOS. Per-event LTP снизила норму точки до 1.0925 (48.7× исходной вместо 108×), однако точка осталась первой на обоих стартах, а free-run остался «..». В этом event-homeostasis arm глобальная norm-matched абляция дала стартовые ranks точки 6/10, но граничные медианы 6/7 и EOS rank 25. Рост нормы — часть сбоя, но ни равная L2-норма, ни одна только use-dependent LTP не являются корректным исправлением.

### Вывод и следующий шаг

Нужно сохранить сильный сигнал на реальной границе и не переносить его на старт. Следующий узкий анализ — разложить знак и величину обновления колонки точки по типу контекста: отрицательное конкурентное обновление на стартовых позициях против положительного обновления на границах; отдельно по четырём temporal bins и по парам одинаковых/разных prompt states. Это проверит, не слабы ли start-коррекции и не совпадают ли их признаки с boundary credit. До измерения не добавлять homeostasis в production, пунктуационную маску или новый output voice.

Артефакты: tools/probes/mesh_spiking_readout_factorization.py; runs/mesh_projector_temporal_bin_norm_20261127.json и .log (код 0, 6.7 мин, peak 5.64 ГБ при cap 6.86 ГБ); runs/mesh_projector_event_homeostasis_20261127.json и .log (код 0, 5.8 мин, peak 5.51 ГБ при cap 6.52 ГБ). Оба прогона ограничены tools/limited_run.py. py_compile и JSON assertions прошли; pytest не запускался. Production-пластичность в ziwago/cortex/spiking_language.py не изменялась.
## 86. Dense softmax рассеивает конкурирующую ошибку; top-128 replay недостаточен (27.11.2026)

### Signed event attribution

На 82 локальных training events записывались фактическая ошибка period-ячейки, вектор mesh-признаков и изменение её 512 весов. Сумма event deltas восстановила наблюдаемую projector delta с max absolute error 2.98e-8. Это связывает расчёт непосредственно с production-обновлениями, а не только с оценкой логитов.

Перед update средняя вероятность токена точки в полной 50 257-way softmax была:
- start: 6.20e-5 (максимум 1.37e-4);
- content: 6.50e-5;
- boundary: 6.86e-5;
- EOS: 8.59e-5.

При проверке logit точки на двух frozen eval-start features:
- 12 boundary target events подняли logit на +2.176 и +2.244;
- все 58 content events опустили его только на −0.000682 и −0.000709;
- 6 start events дали лишь −0.000069 и −0.000071.

То есть целевой boundary-сигнал получает почти полный LTP, а конкурентная ошибка конкретного выходного нейрона остаётся около 1e-4, потому что вероятность распределена по всей огромной vocabulary. Положительный boundary-credit проецируется на start feature с cosine около 0.84–0.87. Это объясняет, почему точка переносится на начало, хотя начало размечено content target.

### Проверка ограниченной локальной конкуренции

На тех же замороженных SNN feature events выполнен только readout counterfactual: projector переобучался online-softmax по текущим top-128 output neurons плюс gold target. Апикальная, temporal encoder и mesh plasticity повторно не выполнялись; обычная генерация запускалась с временно заменённой матрицей projector, а после неё исходная матрица восстанавливалась.

В активном наборе средняя вероятность gold target была 0.0081 на стартах, 0.0088 внутри content, 0.0207 на границах и 0.0111 на EOS — на порядки выше полной softmax. Однако familiar и held-out старты всё равно выбрали точку rank 1, а free-run остался «..». Teacher-forced boundary и EOS ранги совпали с dense arm. Значит, top-128 competition сама по себе не сняла failure; поскольку mesh/apical plasticity была заморожена на dense trajectory, этот probe не проверяет полный end-to-end sparse-learning организм.

### Вывод и следующий шаг

Кодовая причина локализована: ошибка output decoder обучается против всех 50 257 колонок, хотя inference использует тот же полный mesh vocabulary; TDR budget 128 ограничивает только context-readout работу и не ограничивает output classes. Простое расширение отрицательного credit на top-128 не меняет выбор. Следующий узкий контроль — бинарная competition «текущий лучший output neuron против gold target», снова в readout-only replay; если старт перестанет выбирать точку при сохранении boundary rank, переносить тот же competition rule в end-to-end SNN обучение и измерить заново apical/mesh updates. Если нет — причина шире readout loss, и нужен отдельный тест phase-conditioned representations. Ни один из этих алгоритмов пока не внедрён в production.

Артефакты: runs/mesh_period_signed_credit_20261127.json и .log; runs/mesh_active_set_competition_k128_20261127.json и .log; tools/probes/mesh_spiking_readout_factorization.py. Top-128 прогон завершился кодом 0 через tools/limited_run.py за 7.9 мин, peak 5.82 ГБ при cap 6.51 ГБ. py_compile и JSON checks прошли; pytest не запускался. Production plasticity не менялась.
## 87. Fixed top-k competition has two bad endpoints: inert at 128, EOS collapse at 1 (27.11.2026)

### Binary output competition

Повторён тот же dense baseline и тот же сохранённый event feature stream. Readout-only projector replay теперь использовал один текущий top-1 output cell против gold target — один и тот же алгоритм для всех token IDs и фаз. Mesh, apical и temporal plasticity не проигрывались повторно.

### Результат

| Output error set | Gold probability in active set | First winner | Free-run | Gold boundary / EOS |
|---|---:|---|---|---|
| Full 50 257-way softmax | примерно 0.00006 | точка | .. | boundary rank 1, EOS median rank 2 |
| top-128 + gold | 0.008–0.021 | точка | .. | как у dense arm |
| top-1 + gold | примерно 0.48 | EOS | пустой ответ | boundary median rank 39 980 / 14 496; EOS 1 |

При бинарной конкуренции все три teacher-forced EOS позиции стали top-1, но ни один content или boundary target не стал top-1. Стартовый EOS вызвал learned_eos и пустой free-run. Значит, narrow competition чрезмерно усиливает малочисленный EOS-класс; top-128 на frozen dense feature stream, напротив, недостаточно меняет выход.

### Вывод

Это диагностическое сравнение границ, а не поиск удачного k: полная softmax даёт почти нулевую отрицательную ошибку конкретной редкой output-cell; top-128 не сдвигает ответ; бинарная пара переучивается на EOS. Фиксированное глобальное число конкурентов не имеет подтверждённого рабочего значения на этом наборе. Production softmax и пластичность не изменялись; top-k counterfactual не тестировал совместный отклик apical/mesh plasticity, поэтому он не доказывает, что полный организм поведёт себя так же.

Следующий шаг — не sweep значений k, а определить, как сама активная mesh-сборка и её temporal state должны дозировать локальное output competition по смысловой позиции/уверенности, сохраняя единый full-vocabulary decoder. До конкретного контракта и end-to-end проверки не добавлять competition gate или EOS-исключение в production.

Артефакт: runs/mesh_active_set_competition_k1_20261127.json и .log; tools/probes/mesh_spiking_readout_factorization.py. Прогон завершился кодом 0 через tools/limited_run.py за 8.1 мин; peak 5.84 ГБ при cap 6.69 ГБ. py_compile прошёл; pytest не запускался.

## 88. Start/boundary состояние не разделяется переносимо (27.11.2026)

### Измерение

На том же fresh-организме, seed `20261127` и шести balanced-opener парах записаны и сырые временные mesh bins `[4, 512]`, и признаки токенного decoder `[4, 128]` для каждого SNN learning event. Из `82` обновлений получились `6` start и `12` boundary состояний. Для start/boundary использован leave-one-training-pair-out nearest-centroid контроль: события одной пары не попадали одновременно в обучающий centroid и проверочную часть. Метки использовались только для аудита представления.

| Представление | Start внутри разных пар | Boundary внутри разных пар | Start↔boundary между парами | Leave-one-pair-out balanced accuracy |
|---|---:|---:|---:|---:|
| Raw mesh bins, склеенные в вектор | `0.7777` | `0.7209` | `0.7560` | `20.8%` (`5/18`; start `0%`, boundary `41.7%`) |
| Decoder latent bins | `0.8823` | `0.8721` | `0.8854` | `20.8%` (`5/18`; start `0%`, boundary `41.7%`) |

Mean cosine start/boundary centroids внутри каждого bin составил `0.9664–0.9796` в raw mesh и `0.9895–0.9955` после temporal encoder. У сырого mesh между фазами заметно больше геометрического разброса, однако простой фазовый centroid не переносится на оставленную пару; decoder-проекция дополнительно сглаживает направления. В обоих запросах после обучения первый winner остался `.`, free-run — `..`.

### Вывод и пределы

Текущий decoder feature не предоставляет переносимо читаемый start/boundary state для контекстной конкуренции. Raw mesh содержит больше вариации, но в этом six-pair probe она не даёт устойчивого phase label по leave-one-pair-out контролю. Это не доказывает отсутствия нелинейной или химически опосредованной информации: выборка мала, один seed, centroid-классификатор ограничен, а косинус не является полной метрикой состояния. Однако добавлять фазово-зависимый decoder gate сейчас нельзя обосновать — измеренный контекст, которым он должен управляться, пока не сформирован.

Кодовый cross-check не обнаружил отсутствующего recurrent wire: `CorticalSynapticMesh.population_state` уже является владельцем рекуррентного mesh-state; предыдущий surface token входит в следующий mesh input. Decoder error проходит через `Wᵀ`, четыре temporal bins и tick-local eligibility к `recurrent_connection_weights` (`spiking_language.py:157-217`, `moe_cortex.py:1379-1441`). Значит, новый отдельный REC/SON-state сейчас дублировал бы существующую функцию. Следующая задача — не добавить вторую рекуррентность, а измерить, создаёт ли уже подключённый recurrent local-credit путь фазово-специфичные изменения `population_state` и связей на новых ответах. Для этого нужны per-event recurrent weight delta/credit, exact same-state ablation и проверка на отложенных парах; отдельные logits, punctuation/EOS правила и фиксированный `k` не добавлять.

### Артефакты

Диагностический скрипт расширен только анализом сохранённых event states: `tools/probes/mesh_spiking_readout_factorization.py`. Отчёт `runs/mesh_raw_feature_phase_separation_20261127.json`; ограниченный запуск завершился кодом `0` за `6.7` минут, peak `5.66 ГБ` при cap `6.69 ГБ` (`runs/mesh_raw_feature_phase_separation_20261127.log`). Обучение: `82/82` spiking updates, mesh credit на `328` ticks. `py_compile`, синтетическая проверка phase-метрики и `git diff --check` прошли; pytest не запускался. Production-код и веса организма не менялись.

## 89. Recurrent mesh branch is active; phase credit is imbalanced (27.11.2026)

### Live telemetry

Добавлена телеметрия без смены dynamics: отдельно считаются identity carry, recurrent graph term, L2-доля graph component и доля population cells, где recurrent candidate побеждает текущую зональную активность. Синтетический focused test подтвердил оба режима: сильный zonal event перекрывает recurrence; при пустом следующем tick recurrent branch становится выбранной, а graph term измеряется отдельно.

| Target phase | Recurrent branch selected | Graph L2 share in recurrent candidate | Mean recurrent weight delta per token |
|---|---:|---:|---:|
| Start | `75.8%` | `15.66%` | `9.57e-5` |
| Content | `77.2%` | `15.56%` | `1.59e-4` |
| Boundary | `76.4%` | `15.57%` | `7.44e-4` |
| EOS | `78.2%` | `15.56%` | `3.51e-4` |

Это снимает гипотезу о полностью молчащей recurrent mesh: её ветвь выбирается примерно в трёх четвертях population positions. Но local-credit величина неравномерна: средний recurrent edge delta на boundary примерно `4.7×` content и `7.8×` start. На тех же 12 boundary событиях recurrent delta norm sum `0.00893`, на 58 content — `0.00920`; из-за частоты content суммарно получает чуть большую массу, но один boundary event намного сильнее.

### Предел измерения

`recurrent_graph_l2_fraction≈15.6%` — измеренная норма graph term в recurrent candidate, не доля его вклада во все итоговые activity: `torch.maximum(winner_activity, recurrent)` может выбрать zonal или recurrent ветвь отдельно для каждой population cell. `recurrent_branch_selected_fraction` измеряет именно это решение. Телеметрия не доказывает, что обучение рёбер меняет полезный токенный выбор; для этого выполнен отдельный same-state ablation в §90.

Артефакт: `runs/mesh_recurrent_path_phase_20261127.json`, `.log`; probe `tools/probes/mesh_spiking_readout_factorization.py`; focused test `tests/test_mesh_recurrent_contribution_telemetry.py`.

## 90. Learned recurrent edges почти не сдвигают первый token choice (27.11.2026)

### Парная абляция

На свежем организме обучены те же шесть ответных пар. Затем для каждого familiar/held-out `chat()` восстановлены только `recurrent_connection_weights` к pre-training значениям; projector, temporal encoder, зональные связи и остальные learned weights оставлены обученными. `evaluation_context` изолировал dynamic state и RNG между запусками.

| Запрос | First winner trained / recurrent edges reset | Max absolute logit delta | Free-run trained / recurrent edges reset |
|---|---|---:|---|
| Familiar | `. / .` | `6.41e-5` | `.. / ..` |
| Held-out | `. / .` | `6.65e-5` | `.. / ..` |

Норма суммарного изменения recurrent matrix была `0.01839`. В обоих условиях period оставалась rank `1`; при исходных recurrent weights opening ranks были `11–14`. Значит, learned recurrent edge changes не являются причиной первого punctuation winner и не меняют наблюдаемый ответ в этом контроле, несмотря на ненулевую recurrent activity и весовые updates. Это не доказывает бесполезность всех recurrent dynamics: ablation затрагивает только выученные recurrent edges, два запроса, один seed и стартовую позицию; identity carry и весь остальной mesh остаются включены.

### Следующий разрез

Не увеличивать вручную коэффициент graph term `0.15`. Следующая проверка должна записать одновременно `Δmesh_feature` и `Δlogits` в той же recurrent-weight ablation. Малый `Δfeature` укажет на слабую чувствительность mesh output к обученным edges; заметный `Δfeature` при малом `Δlogits` локализует недочёт в projector/readout. Только после этого менять recurrent blend или локальный credit.

Артефакты: `runs/mesh_recurrent_edge_ablation_20261127.json`, `.log`; прогон завершился кодом `0` за `7.2` минуты, peak `5.68 ГБ` при RAM cap `6.91 ГБ`. Production веса не сохранялись и после counterfactual были восстановлены.

## 91. Контракт химии для Neuro Mesh: sender → локальная обработка → группа → общий фон (27.11.2026)

### Целевые функции медиаторов

Химический сигнал — часть динамики sender/receiver, а не отдельный голос за токен. Каждый sender сохраняет авторство химического события; каждый receiver применяет его через собственные рецепторы и вычислительный механизм. Значения концентраций и коэффициенты должны иметь явного владельца, временную динамику, получателя и измеримый эффект.

| Медиатор | Целевая вычислительная функция | Место эффекта |
|---|---|---|
| DA | Точность ошибки предсказания: меняет доверие к доказательству и разрешение локальной eligibility-пластичности, не содержание сигнала | Событийная оценка свидетельства и третий фактор обучения |
| 5-HT | Терпение и поведенческое торможение: продлевает интеграцию при неопределённости и снижает риск преждевременного коммита | Групповая конкуренция и решение о коммите |
| ACh | Внимание, кортикальный SNR и баланс кодирование ↔ извлечение | Локальная обработка входа, рекуррентное удержание/обновление и окно пластичности |
| NE | Адаптивный gain при неожиданной неопределённости; может ускорять реакцию и решение, когда измерена неожиданность | Возбудимость sender-зон, скорость обработки и срочность групповой конкуренции |
| GABA | Тормозный контроль времени, окна конкуренции и устойчивости аттракторов; не удаляет и не стирает представленный контент | Локальная E/I-динамика и временная конкуренция групп |
| Glu | Возбуждающая передача и NMDA-зависимая Hebbian-пластичность, особенно рекуррентных связей | Рекуррентный Mesh и локальные синаптические изменения |

Это функциональные требования к вычислительной архитектуре. Они не утверждают, что упрощённая модель воспроизводит всю физиологию или молекулярную биохимию мозга.

### Три пространственно-временных уровня

1. **Событие/модуль.** Sender выдаёт source-tagged активность и химическое событие с общим `tick_id`: источник, спайковый паттерн, локальная концентрация/рецепторный контекст и измеримые сигналы ошибки, новизны, внимания и энергетической доступности. Receiver применяет химическое состояние к конкретной обработке или синаптической eligibility. Контентный вектор остаётся доступен для аудита и не исчезает из-за химической оценки.
2. **Группа/паттерн/система.** Mesh связывает события нескольких зон по активности, рекуррентному состоянию и времени. Локальная химия входящих зон сохраняет происхождение; рецепторный контекст группы влияет на коалиционную активацию, конкуренцию и групповую eligibility-пластичность. GABA регулирует временное подавление конкурентов; она не является фильтром стирания фактов. Glu поддерживает возбуждающую рекуррентность и изменение связей.
3. **Общий нейромедиаторный фон.** Тонические и фазические пулы получают ограниченный spillover из локальных событий и сигналы организма (ошибка, вознаграждение, внимание, нагрузка, сон). Они меняют базовый режим и временные масштабы сети; один общий положительный множитель для всех путей не считается достаточной реализацией химии.

Локальные, групповые и глобальные уровни — три области действия одних согласованных химических динамик, а не три независимо выдуманных набора коэффициентов. Для каждого уровня должны быть определены источник, мишень, кинетика, эффект и путь обратной связи к следующему тiku.

### Что подключено в текущем коде

`MeshChemicalSnapshot` уже задаёт общий tick и разделяет глобальный словарь актуаторов от локальных зональных `[ATP, ADO, load]` (`ziwago/cortex/moe_cortex.py:1130-1141`). `OrganismIntegratedDriver.tick()` измеряет химию по нагрузке, calcium, прошлой ошибке и вниманию, затем передаёт пакет в action/TRN/FO/лимбический/гиппокампальный и корковый контуры (`ziwago/organism/integrated.py:464-521`). Отдельные зональные спайки и snapshot сохраняются в `ZoneEventFrame`.

В потребителе Mesh локальный коэффициент использует ATP и ADO; `load` записывается для трассировки. Глобально `CorticalSynapticMesh.integrate()` использует `p_release` как общий коэффициент qualified-входа, а ACh — для recurrent retention (`ziwago/cortex/moe_cortex.py`). DA уже модулирует обучение mesh-связей, а фазический DA и ACh доходят до пластичности колонок и синапсов (`ziwago/cortex/spiking_language.py`, `ziwago/core/synapse.py`). Колонки также имеют локальные E/I-контуры, ATP/ADO-зависимые условия и объёмные поля NO/2-AG/H2S.

**Первый живой NE-путь в Mesh подключён.** `SparselyGatedCorticalMoE.step()` измеряет для каждой активной зоны текущий базальный residual `mean(abs(spike - rate_d / phi_max))`; неактивные зоны получают ноль. Снимок химии несёт конфигурационный `ne_baseline` в отдельном `reference_state`, не смешивая его с текущими глобальными актуаторами. `CorticalSynapticMesh.integrate()` центрирует NE occupancy относительно baseline и вычисляет зональный gain `1 + (NE / (NE + NE_ref) - 0.5) * local_error`, ограниченный диапазоном `[0.5, 1.5]`. Он умножает только соответствующий зональный вклад до конкуренции `max` между зонами. При baseline NE или нулевой локальной ошибке gain равен `1`; свидетельство остаётся положительным и не удаляется. Ошибка, gain и победа записываются в `ZoneEventFrame` и per-zone telemetry. Runtime-only `mesh_ne_surprise_gain_enabled` позволяет отключить этот путь для matched ablation без нового состояния checkpoint.

Проверка: `tests/test_mesh_ne_surprise_gain.py` покрывает нейтральность baseline, нулевую ошибку, отключённый путь и переключение winner на одном и том же событии при изменении только локальной ошибки и NE gain. `tests/test_v20_cortical_clock.py` проверяет передачу residual из живого `SparselyGatedCorticalMoE.step()` в `ZoneEventFrame` и runtime ablation; `MeshChemistryWiringTests` проверяет передачу baseline и выключателя из `IntegratedOrganism.tick()`. Вместе с `tests/test_mesh_recurrent_contribution_telemetry.py`: `43 passed`, `runs/ne_mesh_validation_20261127_targeted.log`, peak `1.60 ГБ` при лимите `6.81 ГБ`. Полный `tests/test_integrated_hippocampus.py` дал `64 passed, 1 failed`: отдельный тест `test_fast_path_refreshes_dual_hippocampus_periodically` ожидает refresh каждые 8 `present_fast()` вызовов, тогда как текущая реализация делает полный hippocampus tick каждый раз. Этот контрактный конфликт не относится к Mesh NE.

**Matched normal-chat on/off, 27.11.2026.** На одном свежем checkpoint-free организме (seed `20261127`) обучена одна и та же локальная пара Dolly: 34 токена, 25 спайковых обновлений, 1 эпизод гиппокампа. Каждый arm вызвал обычный `assistant.chat()` на том же prompt, при восстановлении runtime state и RNG. Включённый путь дал активные зональные gain `1.000–1.229`, выключенный — ровно `1.000`. По 40 mesh-событиям среднее абсолютное изменение нормы выходного паттерна `0.4714`, максимальное `1.1168`; ни одно событие не сменило множество зон, получивших победу, среднее абсолютное изменение zonal winner fraction `0.000110` (max `0.03516`). Decoder `range` изменился в среднем на `0.000907` (max `0.002345`), winner contribution — на `0.000893` (max `0.002282`). Все 10 токенов и ответ совпали: `time hyd periods periods periods for time periods time.`; оба ответа не grounded, завершились `sentence_boundary_control`, learned EOS не было. Иными словами, NE путь физически меняет Mesh-амплитуду и слегка меняет decoder statistics, но в этом случае не меняет зональных победителей или текстовый argmax.

Наиболее вероятный кодовый локализатор — `SpikingLanguageLoop.cortical_features()` нормализует `latent.reshape(-1)` через `F.normalize` после temporal encoder (`ziwago/cortex/spiking_language.py`). Это сохраняет направление признака, но отбрасывает его общую амплитуду; измеренная разница Mesh в основном radial, поэтому до обученного token projector проходит лишь небольшое изменение. Это причинная улика, не универсальное доказательство: использовался один локально обученный пример, один prompt и один seed; качество генерации осталось низким и одинаковым в двух условиях.

Артефакты: `tools/probes/mesh_ne_surprise_chat_ablation.py`, `runs/mesh_ne_surprise_chat_ablation_detailed_20261127.json`, `.log`; peak `5.09 ГБ` при лимите `6.27 ГБ`. Следующая правка должна сохранить отдельно нормированное направление temporal pattern и компактный temporal rate-profile в признаках обучаемого декодера. Простое удаление `F.normalize` не проверено и может изменить масштаб всех уже обученных проекций; нужно провести отдельную matched on/off проверку после подключения rate-профиля. До её результата NE остаётся **PARTIAL**.

Важное направление для проверки: нынешний знак ACh-пути повышает recurrent retention вместе с ACh. Это может конфликтовать с требуемым сдвигом encoding ↔ retrieval; до причинной проверки знак и механизм менять вслепую нельзя.

Следовательно, в проекте есть владельцы химического состояния, локальные метаболические поля и отдельные действующие химические пути. Первый NE-модулятор теперь влияет на зональную конкуренцию Mesh, но его end-to-end эффект на генерацию ещё не измерен. Полный source-tagged sender-контракт локального transmitter-релиза и отдельное химическое состояние группы как receptor-контура ещё отсутствуют; причинные роли DA/5-HT/ACh/GABA/Glu в этой новой схеме требуют отдельных matched-проверок. Глобальный chemical bundle сам по себе не доказывает вклад медиатора в решение.

### Порядок реализации и доказательство эффекта

1. Зафиксировать transient-контракт source → release → receptor target → локальное/group/global состояние, с проверкой совпадения `tick_id` и сохранением provenance каждого sender.
2. Подключать медиаторы по их функции: DA к precision/eligibility; ACh к SNR и кодированию/извлечению; NE к реакции на измеренную неожиданность и скорости обработки; 5-HT к терпеливой интеграции/коммиту; GABA к временному E/I-конкурсу; Glu к рекуррентной NMDA-пластичности.
3. На одинаковом состоянии и входе аблировать каждый уровень отдельно. Записывать `Δsender spikes`, `Δmesh population`, `Δgroup activation`, `Δeligibility/weights` и `Δdecoder output`, а также подтверждать восстановление исходной динамики после выключателя.
4. Ни одна новая химическая связь не считается действующей по наличию поля или вызову: необходимы ненулевая передача, изменение назначенной величины, downstream-потребитель и matched ablation. Это тот же критерий жизни механизма, что в §8.

### Расширяемость без повторной перестройки Mesh

Первый набор — DA, 5-HT, ACh, NE, GABA и Glu. Контракт не должен зашивать этот список в единственную матрицу коэффициентов: химическое событие хранит идентификатор медиатора, sender, временной тик и пространственный scope; профиль receiver задаёт рецептор, кинетику и целевую функцию. Добавление следующего медиатора требует определить эти поля и доказать эффект, но не менять формат спайкового паттерна или переписывать рекуррентный интегратор. Неизвестный/ещё не подключённый канал сохраняется в provenance и явно помечается как неактивный, без ложного статуса «wired».

Первый кодовый срез использует существующих владельцев и временные поля, не добавляя отдельного checkpoint-state. Rate-profile добавлен к тому же decoder в §92; matched `chat()` on/off и контрфактическое удаление rate-блока из логитов выполнены. Следующий шаг — проверить блок на нескольких обучающих примерах и held-out запросах, затем закрыть сквозную роль DA и проверить текущий ACh→retention знак; после этого связать GABA/Glu с локальной рекуррентной E/I- и NMDA-пластичностью и уточнить 5-HT-модуляцию интеграции/коммита. Не вводить второй chemistry controller или универсальный scalar gain.

## 92. Temporal rate-profile в едином mesh decoder (27.11.2026)

Из matched `assistant.chat()` on/off-прогона (§91) установлено: локальный NE gain заметно менял норму mesh output (`mean |Δnorm|=0.4714` по 40 событиям), но decoder statistics сдвигались слабо, а 10 token choices совпали. В `SpikingLanguageLoop` это объяснялось нормировкой всей flattened temporal проекции: общий масштаб активности терялся до `w_projector`.

Новый decoder contract `architecture_id = mesh-contextual-v2-rate-profile` сохраняет оба независимых аспекта одного mesh-паттерна:

```text
A[t, j] = mean over mesh rows of mesh_activity[t, :, j]
P[b, j] = adaptive_average_pool_time(A)[b, j]
u       = flatten(P @ temporal_encoder)             # 4 × 128 = 512
direction = normalize(u)                            # pattern shape
rate[b] = mean_j(abs(P[b, j])) / (2 * sqrt(4))      # amplitude by time bin
features = concat(direction, rate[0:4])              # 516 total
token_logits = features @ w_projector[516, vocabulary]
```

Активность mesh ограничена `[0, 2]`, поэтому L2-норма rate-блока не превышает 1 при сохранении различий амплитуды. Блок входит в тот же обучаемый token decoder, это не вторая голова и не post-decoder поправка логитов. Local CE возвращает четыре rate-кредита в соответствующие временные популяции через производную средней абсолютной активности; этот population credit складывается с pattern credit перед существующим mesh eligibility/DA update. Latent encoder получает только 512-мерный pattern credit.

Ledger обычного `chat()` теперь пишет `pattern_direction_norm`, `temporal_rate_profile_norm` и четыре rate-значения на каждый token. Matched-прогон выполнен на том же seed и той же локально обученной Dolly-паре, без checkpoint: 34 обучающих токена, 25 spiking updates, 1 эпизод гиппокампа. On/off использовали один state и восстановленный RNG. Норма mesh output различалась в среднем на `0.71045` по 16 событиям; норма rate-блока — на `0.00987`, L2-разница четырёх rate-значений — `0.01014`. Норма direction-блока совпадала с точностью до `7.5e-8`; decoder `range` менялся в среднем на `0.00105`. Полный rate-вклад имел L2-норму логитов примерно `0.0168–0.0283`. Контрфактическое вычитание rate-вклада не изменило победителя ни на одной из четырёх позиций в обоих arm. Все четыре token choices on/off совпали: `time hyd periods.`; обе генерации завершились через `sentence_boundary_control`, без learned EOS и grounding. Rate-путь поэтому достигает логитов и меняет их, но в этом случае не меняет argmax и не подтверждает улучшение ответа.

Во время обучения норма изменения rate-строк проектора составила `0.14577` против `0.97164` у pattern-строк (отношение `0.1500`); норма изменения temporal encoder — `0.00615`, суммарный mesh update — `0.001055`. Это подтверждает ненулевое обновление обоих блоков на локальной паре, но не доказывает полезное обобщение. Новый layout требует свежего обучения: старый `mesh-contextual-v2` state отвергается по `architecture_id`, проектор изменён с 512 до 516 компонент.

Прогон занял `73.62 с`, пик процесса — `5.23 ГБ` при лимите `6.10 ГБ` (`tools/limited_run.py`). Артефакты: `tools/probes/mesh_ne_surprise_chat_ablation.py`, `runs/mesh_ne_surprise_chat_ablation_rate_credit_metrics_20261127.json` и соответствующий `.log`; предшествующие версии отчёта сохранены рядом. Следующий диагностический шаг — обучить несколько разнообразных примеров и повторить ту же абляцию на held-out запросах, не поднимая вручную масштаб rate-пути по одному случаю.

## 93. Контракт `MeshVectorFrame` и граница динамического снимка (27.11.2026)

### Контракт

Production mesh владеет рекуррентным `population_state`; один dwell выдаёт упорядоченные `ZoneEventFrame` с `tick_id` и `mesh_activity`. `SpikingLanguageLoop` строит на каждом таком тике обучаемый `MeshVectorFrame(tick_id, vec_t)` с `vec_t ∈ R^256`. Это mesh-представление, не `PredictiveCodingCorticalReadout.d_state` и не его 256D пространство.

Для вычисления единственного token decoder текущая реализация адаптивно сводит временную ось в четыре bins, применяет общий обучаемый temporal encoder `256→128`, нормирует 512-мерный pattern block и добавляет четыре амплитудных rate-признака. Итоговый decoder feature имеет 516 компонент. Временные `tick_id`, 256D frame bins и исходные population ticks остаются в runtime-пути для credit attribution и диагностики; декодерные веса не копируются в branch snapshot.

Local token CE передаёт credit по цепочке `w_projector → temporal_encoder → MeshVectorFrame encoder → исходные mesh ticks → zone/recurrent eligibility`. Rate-credit добавляется на уровне исходных mesh populations. Фазовый DA и tick-aligned `nmda_gain` из химического snapshot модулируют только обновление весов Mesh. Средние применённые значения и число обработанных ticks включены в train-wave telemetry. Снимок ветви содержит только изменяемую runtime-динамику (`last_mesh_vector_bins`, tick IDs и mesh state); `mesh_vector_encoder`, `temporal_encoder` и `w_projector` остаются общими весами.

### Контракт химии на Mesh

На сегодня подтверждённая схема состоит из трёх адресуемых уровней, но не из трёх копий одного медиаторного вектора:

1. **Локальная спецификация зоны:** ATP/ADO дают локальную передачу; load сохраняется и трассируется, но Mesh пока им не управляет.
2. **Групповая активация:** zone prediction error вместе с глобальным NE задаёт отдельный ограниченный gain каждой зоны до конкуренции.
3. **Общий фон:** глобальный `p_release` масштабирует qualified input, глобальный ACh меняет recurrent retention, а фазовый DA и относительный `nmda_gain` из chemistry snapshot модулируют local mesh plasticity. Отрицательный RPE через 5HT меняет порог commit действий, а производные D1/D2, NE reset и SNR коэффициенты доходят до существующих входов колонок. Детальная карта эффектов и ограничений приведена в §94.

Сигнал локальной ошибки, eligibility и chemistry snapshot совпадают по mesh tick. Локальных концентраций DA/5HT/NE/ACh/GABA/Glu в `zone_state` нет. Глобальные рецепторные действия не выдаются за локальные концентрации. Открыты локальное действие поля нагрузки в Mesh, отдельный consumer для α2A occupancy и причинная оценка chemistry profiles на выходах обученного организма.

### Проверки контракта

`tests/test_mesh_vector_contract_v3.py` проверяет ширину 256D, сохранение порядка tick IDs, обратный local credit через обе проекции и mesh, явный отказ старому `architecture_id`, branch snapshot без общих обучаемых матриц и сохранение episode-ID provenance на адаптере контекста до Mesh. Эти проверки подтверждают структуру и путь данных; они не подтверждают обученную полезную генерацию.

**No-training `chat()` smoke 27.11.2026:** свежий организм без checkpoint и без вызовов обучения прошёл обычный `assistant.chat()` до `_language_token_distribution()` с `architecture_id=mesh-contextual-v3-mesh-vector-256-rate-profile`. Decoder честно завершил маршрут ошибкой `The mesh decoder has no learned vocabulary`; `token_ids=0`, `total_updates` осталось `0→0`. Это ожидаемое отсутствие генератора у необученного организма, а не успешная генерация. Прогон шёл через `tools/limited_run.py`; elapsed `8.915 с`, peak `4.20 ГБ` при лимите `5.45 ГБ`. Артефакты: `tools/probes/mesh_v3_untrained_chat_smoke.py`, `runs/mesh_v3_untrained_chat_smoke_20261127.json`, `.log`.

**Эпизодический adapter:** после CA3-адресации и префиксной проверки continuation votes превращаются в один token-code context cue до MoE/Mesh. Теперь cue несёт в token evidence provenance: recalled DHT episode IDs/scores, episode IDs с положительной CA3/query/prefix проверкой, число cue-кандидатов и норму фактически переданного вектора. При hippo ablation provenance явно помечается выключенным и не переиспользует ID предыдущего шага. Путь не добавляет эпизодные logits и не меняет shortlist/output vocabulary. Это контракт и наблюдаемость; причинный эффект эпизодического cue по-прежнему должен проверяться на обученном организме.

Проверки после этих изменений: `py_compile` прошёл; адресный набор `test_mesh_vector_contract_v3.py`, `test_mesh_ne_surprise_gain.py`, `test_mesh_recurrent_contribution_telemetry.py`, `test_v20_cortical_sleep_plasticity.py` — `15 passed`. Проверено, что `CorticalSynapticMesh.population_state` и tick входят в branch snapshot и восстанавливаются, shared zone/recurrent edge weights не копируются, SWS учитывает зональный и recurrent mesh-пути без sprouting, REM создаёт поддержанные свежими/старыми трассами связи, а tick-aligned `nmda_gain` доходит из кадра до рекуррентного обновления, не меняя zonal weights. В тесте исправлено устаревшее ожидание `6→8` посещённых путей: к локальным синапсам колонок добавлены два mesh-пути. Pytest выдал только предупреждение о занятом/недоступном cache path (`WinError 183`); код завершения `0`. Это набор контрактов, не полный pytest.

## 94. Передача медиаторов от источника до рецептора в Neuro Mesh (27.11.2026)

### Часы и масштаб сигналов

В рабочем языковом контуре `IntegratedOrganism.tick` вызывает `OrganismPhysiology.advance` один раз за модельную миллисекунду. На вход идут измерения предыдущего тика (нагрузка зон, кальций, ошибка и внимание) и текущий внешний вход для drive. Физиология формирует пакет, который затем дополняют лимбическая система, гиппокамп и расширенная химия. В этом же тике `SparselyGatedCorticalMoE.step` передаёт скаляры в колонки и фиксирует копию для Mesh. При нескольких тиках на токен `present` сохраняет последовательность кадров. Время ниже дано в единицах симуляции. [Часы и порядок отправителей](ziwago/organism/integrated.py#L457), [уравнения физиологии](ziwago/organism/physiology.py#L271), [константы времени](ziwago/config.py#L193).

| Уровень | Что действительно передаётся | Где действует |
|---|---|---|
| Локальный | Спайки с осью зоны и нейрона. Отдельно в снимке `zone_state[z] = (ATP, ADO, load)`. Проводимости GABA и NMDA вычисляет сама колонка. | Энергия и A1 меняют передачу отдельных зон. До сравнения зон Mesh применяет `ATP / (1 + (ADO/0.35)²)`. Нагрузка участвует в обновлении ATP/ADO в физиологии. Третья колонка снимка внутри Mesh служит телеметрии. |
| Групповой | Для активной зоны вычисляется средний по нейронам `abs(spike − rate_d/phi_max)` с ограничением до единицы. В неактивной зоне ошибка нулевая. | Общий NE вместе с **ошибкой этой зоны** меняет её вклад в конкуренцию по целевой популяции. PV/SST/VIP регулируют группы клеток внутри самой колонки. Общий химический пакет не содержит отдельных концентраций шести медиаторов на каждую группу. |
| Глобальный | Физиология владеет DA, 5HT, ACh и NE. `ExtendedChemistry` выдаёт производные коэффициенты, в том числе `gaba_tonic` и `nmda_gain`. Эффективный фазовый DA существует в пакете конкретного тика. | Общий `p_release` масштабирует вход Mesh, ACh влияет на удержание рекуррентной активности, DA и NMDA читаются при локальной пластичности. В колонке и Mesh один сигнал может иметь разные рецепторы. |

Источники вычисления и формата кадров находятся в [MoE и Mesh](ziwago/cortex/moe_cortex.py), [колонке](ziwago/cortex/column.py) и [расширенной химии](ziwago/chemistry/agents.py).

### Карта шести медиаторов

| Медиатор | Отправитель, время и форма | Рецептор и измеряемое действие | Граница в текущем коде |
|---|---|---|---|
| DA | Тонус релаксирует к `da_tonic_target` с τ=60000 мс. `training_reward` и `settle` вызывают `reward(rpe)` для ограниченного знакового импульса, который затухает с τ=100 мс. Текущий пакет тика дополняют валентность лимбики и VTA burst гиппокампа. | Тонус входит в `f_mod` и баланс Go/NoGo. Фазовый DA модулирует eligibility колонок и Mesh. D1/D2-профиль теперь поступает в уже существующие поля колонки, где меняет апикальный NMDA и рекуррентный гейн. В адаптивном dwell учитывается стоимость вычисления. Измеряются DA кадра, коэффициенты профиля, mesh update и колоночные гейны. | Входной Mesh и recurrent Mesh получают one tick DA. При выключении `mesh_phasic_da_enabled` обнуляется только рецептор Mesh. Знак DA меняет величину шага с положительным множителем, знак самого обновления задаёт credit. Польза D1/D2 пока проверена как доставка и действие на гейны, не как генерация. |
| 5HT | `s.ht` релаксирует к `ht_target` с τ=2000 мс. Reward с отрицательным RPE повышает его на `0.02 × |RPE|`, сохраняя прежний используемый в проекте коэффициент. Положительный RPE не повышает 5HT. | `ContextualActionGate.step` добавляет `ht_gain × ht` в порог накопителя. Проверены фактические `action_result.threshold` и его точное изменение после отрицательного reward. | У Mesh собственного 5HT-рецептора ожидания нет. Рост порога commit действия не означает изменение токенных logits. |
| ACh | Цель зависит от последнего внимания и давления сна. В NREM вклад внимания снимается, τ меняется с 500 на 100 мс. Скаляром передаётся в пакет и в гиппокамп. | В колонке усиливает вход FF, открывает VIP-ветвь, уменьшает рекуррентный гейн и влияет на мембранный порог. В синапсе регулирует теги и накопление eligibility. В гиппокампе меняет EC/CA3-кодирование и участвует в гейте SWR. В Mesh рост ACh увеличивает `recurrent_retention` до ограничения. | Знак влияния на рекуррентность колонки и Mesh расходится. Имеются два разных потребителя. Пригодность такого сочетания для кодирования/извлечения открыта. Измерять `recurrent_retention`, отношение FF/REC и изменение удержанного паттерна при одинаковых входных событиях. |
| NE | Сигнал стремится к `ne_baseline + ne_novelty_gain × novelty` с τ=75 мс. В `tick` novelty берётся из предыдущей ошибки. | NE входит в `f_mod`, таламический relay, гейн функции спайковой частоты и подавление шума при стохастическом режиме. В Mesh зональный гейн зависит от NE и ошибки конкретной зоны. Производный Network Reset ослабляет удержание при неожиданном состоянии; α2A-сигнал меняет рекуррентный гейн PFC относительно базового тонуса. Видны `prediction_error`, `mesh_ne_surprise_gain`, `network_reset` и `alpha2a_recurrent_delta`. | `ne_phasic` в Bio-RWKV получает скаляр NE из контекста. Гиппокампальный `lc_ne_burst` туда не добавляется. α2A — упрощённый reference-centered receiver на существующем PFC recurrent gate; его влияние на ответы ещё не оценивалось. |
| GABA | В колонке предшествующие пирамидальные спайки возбуждают PV. Апикальный вход и VIP формируют SST. Колонка интегрирует внутренние состояния на тиках. Глобальный ALLO релаксирует в зависимости от stress/arousal (τ=60 с) и задаёт `gaba_tonic = 1 + 1.5 × allo`. Эндогенные опиоиды через `disinhibition` меняют силу торможения. | PV даёт `g_gaba_pv` для сомы, SST даёт `g_sst_apical` для дендрита. Нейрон переводит проводимости в токи с учётом мембранного состояния. Наблюдаемы `pv_gaba_conductance_mean`, `sst_apical_gaba_conductance_mean`, пороговый зазор и спайки. | В Mesh попадают уже обработанные спайки. `gaba_tonic` присутствует в полном снимке при включённой расширенной химии. Прямой Mesh-рецептор GABA или зональный вектор концентраций GABA не реализован. |
| Glu/NMDA | Базальное возбуждение моделируется AMPA-проводимостью. Апикальная NMDA-проводимость идёт от FB, возможен вход в L5. Отдельно расширенная химия вычисляет относительный `nmda_gain` по D-серину, глицину, Zn и DHEA. D-серин и Zn следуют активности с τ=120 с и 0.5 с, DHEA следует arousal с τ=300 с, глицин в этом источнике тонический. | В нейроне `g_fb_eff` зависит от напряжения и `nmda_gain`. В Mesh коэффициент умножает рекуррентную пластичность тика. Измеримы апикальный ток `last_i_fb`, применённое среднее `synaptic_mesh_recurrent_nmda_gain_mean` и фактическое изменение рекуррентных весов. | `nmda_gain` представляет действие коагонистов. Концентрация глутамата в зоне не вычисляется. Локальный H₂S накапливается в `VolumeTransmission`, но путь H₂S → D-серин не подключён. `glutamine_replenish_rate()` также не поставляет значение активному синапсу. |

Опорные реализации — [физиология](ziwago/organism/physiology.py), [расширенные профили](ziwago/chemistry/agents.py), [базовый химический модуль](ziwago/chemistry/modulators.py), [объёмные поля](ziwago/chemistry/volume.py), [нейрон](ziwago/core/neuron.py), [синаптическая пластичность](ziwago/core/synapse.py), [порог действия](ziwago/action/contextual.py) и [эпизодическое кодирование](ziwago/memory/hippocampus.py). Объёмная передача имеет два действующих соседних выхода. Активные колонки поставляют Ca и спайки после коркового шага. Нормированное поле NO поступает в локальную пластичность, а ejection от 2-AG уменьшает ресурс `w_rec.u_syn` на последующем шаге колонки. Поле H₂S доступно для наблюдения.

Коэффициенты `d1_nmda_boost`, `d2_flexibility`, `network_reset` и `snr_boost` вычислялись в расширенной химии, но до этого изменения активный драйвер их не включал в `organism_context`. Теперь они поступают в существующие рецепторные поля колонки и отражаются в измеренных `ff_modulator_gain` и `recurrent_modulator_gain`. Проверка подтверждает путь sender → context → колонка → применённый гейн. Отдельная причинная абляция на ответах ещё не проводилась.

### Исправленная связь и проверяемый эффект

Раньше `SpikingLanguageLoop.learn` читал один DA после всего токена через `flat.modulator_bundle()`. Теперь отправитель сохраняет эффективный `da_phasic` вместе с номером тика. `MeshChemicalSnapshot.plasticity_at(t)` проверяет совпадение времени и выдаёт `MeshPlasticitySample(t, da_phasic, nmda_gain)`. Обе eligibility-матрицы, credit и рецепторные факторы относятся к одному кадру. Входные связи получают множитель `clip(0.5 + da_phasic, 0.25, 2)`, рекуррентные дополнительно получают `nmda_gain`. Формула усиления и её пределы сохранены. Флаг `core.mesh_phasic_da_enabled=False` зануляет фазовую составляющую только на данном рецепторе. Исходная химия и колоночный DA остаются доступны. В отчёте волны `synaptic_mesh_da_phasic_mean` и `synaptic_mesh_da_phasic_ticks` учитывают кадры, на которые подан credit. В среднем могут взаимно компенсироваться положительные и отрицательные значения.

Кадр без обоих следов пропускается при обновлении Mesh. Неполная пара следов, неверный порядок или потеря химии в контуре с часами дают ошибку до расширения словаря и записи весов. Снимок ветви содержит состояние физиологии, систем-отправителей, популяции Mesh и её часов. Химические факторы живут в кадре до потребления, общего буфера последнего DA между ветвями нет. Контроль с восстановлением родителя проверяет воспроизводимость сырой химии и независимость ранее выданного кадра. Выход для словаря вычисляется из временных признаков и `w_projector`. Поле `global_chemistry` в журнале описывает контекст вычисления. [Доставка и кредит](ziwago/cortex/spiking_language.py), [единственный выход в распределении токена и снимок ветви](ziwago/organism/flat.py).

### NE α2A: reference-centered действие в PFC

`ExtendedChemistry.ne_receptor_profile()` создаёт текущий `alpha2a_tonus` и тот же профиль при configured `ne_baseline`. Оба значения уходят через `organism_context`; базовая величина хранится в `MeshChemicalSnapshot.reference_state`, текущая — в `global_state`. PFC-колонка (`ZoneCfg.g >= 0.7`) применяет разность `current − reference` к уже существующему recurrent gate: `max(0.15, existing_gate + alpha2a_delta)`. При базовом NE delta равна нулю. Это безразмерный упрощённый рецепторный срез, не отдельная динамическая HCN-модель; коэффициент передачи не добавлялся. `core.column_alpha2a_enabled=False` выключает только этот PFC receiver; sensory columns не меняются. Высоко-NE/ошибочный `network_reset` остаётся отдельным путём с отдельной метрикой.

Адресная проверка [`MeshChemistryWiringTests`](tests/test_integrated_hippocampus.py) и NE Mesh tests: **8 passed**, пик **1.62 ГБ** при лимите **5.50 ГБ** ([журнал](runs/mesh_alpha2a_receiver_20261127.log)). На одинаковом входе выключатель меняет только recurrent gate PFC на измеряемое `alpha2a_delta`; FF gain и network-reset остаются неизменными. На сенсорной колонке изменение не применяется. Это подтверждает проводку и рецепторный участок, но не пользу для генерации.

| Адресная проверка | Что установлено |
|---|---|
| Малый организм, реальный `present`, 3 тика, вызов настоящего получателя | Фазовый DA последнего кадра превышает DA базового пакета. В самом `Mesh.learn` три пары `(tick_id, DA)` совпали с тремя исходными кадрами. |
| Два одинаковых ребра, начальный ряд `[0.5, 0.5]`, противоположный credit двух тиков | При включённом рецепторе зональный ряд стал `[0.5375, 0.4625]`, рекуррентный остался `[0.5, 0.5]`. При выключении зональный ряд остался исходным, рекуррентный стал `[0.4625, 0.5375]`. Во всех случаях одна и та же последовательность NMDA. Логиты на фиксированных событиях и исходных весах совпали поэлементно. |
| Потеря химии, пропуск непластического тика, повтор ветви | Обнаружены отсутствующий и рассинхронизированный снимки. Credit прошёл только на индексы с парными следами. После восстановления родителя совпали номер тика, зональная и глобальная химия, включая вход колонки. |

Проверки и измерения приведены в [тестах контракта Mesh](tests/test_mesh_vector_contract_v3.py), [интеграционном тесте отправителей](tests/test_integrated_hippocampus.py) и [журнале запуска](runs/mesh_chemistry_tick_contract_20261127.log). Последний адресный набор — **30 passed за 4.84 с**, пик памяти процесса **1.60 ГБ** при лимите 4.16 ГБ. Отдельная проверка 5HT и соседних chemistry regressions дала **13 passed за 4.44 с**. Проверялись доставка DA и NMDA по кадрам, действие DA-рецептора на веса, действие 5HT на порог действия, поля профилей колонки и отсутствие изменения logits на фиксированных событиях. Полезная генерация остаётся предметом отдельной поведенческой оценки обученного организма.

## 95. P1: live `assistant.chat()` на текущем v3 mesh после локальной пары (27.11.2026)

`Produce/checkpoints` не содержит обученного checkpoint с текущим `architecture_id=mesh-contextual-v3-mesh-vector-256-rate-profile`. P3 reports также явно говорят `checkpoint_loaded=false` и сохраняют метрики, не весовое состояние. Поэтому для первой live-трассы применён предусмотренный планом узкий Mesh-only scope: свежий полный организм, одна Dolly-15k пара, 34 target tokens, затем обычный `assistant.chat()` в том же процессе и на том же изменённом состоянии; обучение не выносилось за пределы этой пары и checkpoint не заявлялся.

В этой паре 25 из 25 спайковых token updates имели ненулевые raster и decoder features; `synaptic_mesh_update_norm_sum=0.001892`, `physiology_blocked_pairs=0`. Живой чат вошёл в `beam_decoder`, в словаре было `50 257` token IDs. На первой позиции выбрался learned EOS `50256`; содержательных токенов `0`, текст пустой, `generation_finish_reason=learned_eos`, `fallback_used=false`, grounding остался `passive_diagnostic_only` и `grounded=false`. Первая позиция записала 1 188 spike events; зональные события и Mesh pattern были ненулевыми, TDR context присутствовал, но `episodic_norm=0`, `recall=no_recall`. Это локализует наблюдённый отказ в начальном decoder decision на этом одном примере; это не доказывает, что единственная причина — EOS training exposure, и не доказывает общее качество архитектуры.

Ресурсный запуск: первый Job Object cap `4.28 ГБ` остановил процесс при временной аллокации 4 МиБ. Повтор с одним CPU/interop-потоком завершился за `117.1 с`, пик приватной памяти `4.63 ГБ` при лимите `4.96 ГБ`. Артефакты: [полная трасса](runs/mesh_v3_trained_chat_trace_20261127.json), [успешный журнал](runs/mesh_v3_trained_chat_trace_retry_20261127.log), [безопасно остановленная первая попытка](runs/mesh_v3_trained_chat_trace_20261127.log). Trace обученного в памяти состояния не является checkpoint-based evaluation; для такого вывода нужен сохранённый совместимый v3 checkpoint.
## 96. P1: распределение Mesh на первом токене и EOS (27.11.2026)

Для exact pair из §95 выполнен один bounded local spiking train-pair, затем production-aligned input preparation и один вызов `_language_token_distribution(q, [], 0)`. Вызов снят до beam/VTE; ни logits, ни состояние декодера probe не корректировал. Совпадение SHA pair с обычным `chat()` trace подтверждено (`de4331f321c12420371503c160cf408f17abd02e39e12f6ff643c500b230d7da`). Полный словарь — `50 257`.

| Кандидат | Ранг | Raw logit | Softmax probability | Отношение к uniform `1/50257` |
|---|---:|---:|---:|---:|
| `<|endoftext|>` (`50256`) | 1 | `0.1985747` | `2.42684e-5` | `1.220×` |
| Target ` Cam` (`7298`) | 22 | `0.1323424` | `2.27132e-5` | `1.141×` |

Разница logits EOS−target равна `0.0662323`. EOS действительно выигрывает, но численно это слабое преимущество на почти равномерном выходе, а не уверенная EOS-активация. Содержательный первый target тоже остаётся далеко от победы. Это один prompt/target после одной пары, без текущего v3 checkpoint; результат не оценивает общую генерацию. В функции обучения response targets задаются как `[*response_ids, eos_token_id]`, то есть EOS обучается в конце ответа, а не как начальный токен.

Артефакты: [first-token distribution JSON](runs/mesh_v3_first_token_decoder_direct_retry2_20261127.json), [ограниченный запуск](runs/mesh_v3_first_token_decoder_direct_retry2_20261127.log), [probe](tools/probes/mesh_contextual_v2_p1_chat_trace.py). Первый полный live `assistant.chat()` ранее остановился на learned EOS на той же паре (§95). Успешный one-step запуск потребовал cap `5.81 ГБ`, peak `4.63 ГБ`; две более ранние попытки с cap `4.14/4.17 ГБ` были остановлены лимитером.

## 97. P3: same-state causal ablation контекстных источников (27.11.2026)

Сначала на Dolly line 3 обучены `spiking+dendritic+hippocampus` на одном примере; затем один фиксированный held-out prompt/response из line 4 прошёл по восьми target позициям. Checkpoint не загружался, held-out response IDs в address bank не подмешивались, Mesh decoder каждый раз сохранял весь словарь. `evaluation_context` восстанавливал то же dynamic state и RNG между шестью условиями.

| Условие | Mean NLL / 8 targets | Первый target rank | Top-1 / Top-5 | Δ Mesh pattern vs mesh-only |
|---|---:|---:|---:|---|
| mesh-only | `10.785953` | `34402` | `0/8`, `0/8` | — |
| readout-only | `10.786170` | `34331` | `0/8`, `0/8` | cosine `.96936`, L2 `2.5934` |
| TDR-only | `10.785958` | `34411` | `0/8`, `0/8` | cosine `.999965`, L2 `.07765` |
| episodic-only | `10.785958` | `34366` | `0/8`, `0/8` | cosine `.999955`, L2 `.12292` |
| CA3-only | `10.785953` | `34402` | `0/8`, `0/8` | cosine `1.00000`, L2 `0` |
| all sources | `10.786196` | `34356` | `0/8`, `0/8` | cosine `.95669`, L2 `2.6483` |

Все шесть вариантов оставили EOS первым кандидатом на позиции 0. Readout ощутимо менял Mesh population pattern, но held-out NLL стал хуже на `0.000217`. TDR и episodic изменили pattern гораздо меньше; изолированный TDR адресовал 2/8 target tokens, но не поднял ни один в top-5. В all-context условии TDR передал 25 адресов и Pool C дал до 16 episodic candidates, но NLL ухудшился на `0.000243`. CA3 не выдал cue: для held-out query resonance `0.357672` ниже разрешающего threshold `0.985`; состояние trace `below_resonance_threshold`. Это доказывает причинное изменение представления от некоторых источников, но не их полезность для target rank.

### Сила cue и confidence

`_language_score_context()` превращает score values в softmax-взвешенную сумму token vectors и нормализует результат. При сборке `mesh_state` каждый ненулевой readout, episodic и TDR cue снова нормализуется перед сложением. Следовательно, internal confidence распределения управляет **направлением** cue, но не его амплитудой: каждый присутствующий источник имеет единичную базовую силу. Поля `readout_norm/tdr_norm/episodic_norm≈1` — нормы уже нормированных векторов, не оценки доверия. CA3 — отдельный контракт: нормированный cue умножается на measured resonance и удаляется при неразрешённом поиске. Никакой gain/fusion scale в этой работе не менялся.

Артефакты: [6-arm JSON](runs/mesh_contextual_v3_p3_source_ablation_20261127.json), [log](runs/mesh_contextual_v3_p3_source_ablation_20261127.log), [probe](tools/probes/mesh_contextual_v2_p3_context_ablation.py). Peak `5.00 ГБ` при Job cap `5.36 ГБ`, elapsed `1.6 min`.

## 98. Зональный load: delayed physiology, не прямой Mesh gain (27.11.2026)

`IntegratedOrganism._observe_cortical_load()` для активной зоны считает индекс нагрузки как `baseline_load + firing_rate/spike_reference_per_ms + current/current_reference`. Текущий составной ток включает FF, FB, inhibitory currents, `1.5` и среднюю абсолютную noise. В configuration значения — `baseline_load=0.05`, `spike_reference_per_ms=0.05`, `current_reference=100.0`. Результат сохраняется как `previous_load`; на следующем owner tick `OrganismPhysiology.advance()` использует `effective_load = load + calcium_load_gain * CaSignal`, чтобы изменить локальные ATP-burn (`0.0002/ms`) и ADO-production (`0.0004/ms`). Следующий Mesh tick применяет получившиеся ATP/ADO в local transmission gain.

Отдельный `zone_load` также попадает в `MeshChemicalSnapshot.zone_state[:,2]` и per-zone telemetry, но сам `CorticalSynapticMesh.integrate()` для same-tick transmission читает только `[:,0]` ATP и `[:,1]` ADO. Поэтому поле не мёртвое во всём организме: у него есть delayed путь через физиологию, но нет прямого load-рецептора в Mesh. В live response trace измеренный диапазон по 16 зонам составил `0.05…18.703`; это четыре близких tick кадра одного запроса, не калибровочное распределение. Не перенаправлял load в Mesh gain без отдельной причинной проверки.

Код: [sender и следующий owner tick](ziwago/organism/integrated.py), [физиологическая нагрузка](ziwago/organism/physiology.py), [snapshot и Mesh receiver](ziwago/cortex/moe_cortex.py). Измеренные кадры находятся в [live chat trace](runs/mesh_v3_trained_chat_trace_20261127.json).

## 99. Некалиброванная концентрация score источников Mesh (27.11.2026)

Добавлена read-only телеметрия в `_language_token_components`: `candidate_count`, `selected_count`, softmax-вес top-1 среди выбранных 16 оценок, нормированная энтропия, разрыв top-1/top-2 и score-span. Поле явно помечено `uncalibrated_context_score_distribution`: эти оценки сравнивают кандидатов внутри источника, но не являются вероятностью правильности, межисточниковой уверенностью или mesh gain. Изменения не масштабируют cue, не меняют порядок fusion и не участвуют в decoder logits. Для CA3 отдельно записывается измеренный resonance и статус разрешения следа.

Повторена та же six-arm абляция с seed `20261127`, теми же Dolly line 3/4 и динамическим restore. Checkpoint не загружался. Все mean NLL и first-target ranks побитово совпали с предыдущим коротким прогоном; top-1/top-5 остались `0/8` во всех условиях. На первом held-out шаге:

| Источник | Кандидаты → выбранные | Top-1 softmax weight | Нормированная энтропия | Raw top gap | Score span |
|---|---:|---:|---:|---:|---:|
| Readout-only | `25 → 16` | `0.0660` | `0.999963` | `0.05818` | `0.05819` |
| TDR-only | `25 → 16` | `0.1331` | `0.985742` | `0.5000` | `0.9375` |
| Episodic-only | `16 → 16` | `0.0679` | `0.999744` | `0.02038` | `0.12401` |
| All sources: readout | `25 → 16` | `0.0660` | `0.999963` | `0.05818` | `0.05819` |
| All sources: episodic | `16 → 16` | `0.0679` | `0.999744` | `0.02038` | `0.12401` |
| All sources: TDR | `25 → 16` | `0.1455` | `0.968670` | `0.22222` | `1.22222` |

Readout и эпизодический score distributions на этой позиции почти равномерны внутри своего top-16. TDR более концентрирован, особенно в combined условии, но этот рост концентрации не улучшил held-out target ranking/NLL. Это делает концентрацию полезным диагностическим признаком, но не обосновывает её как gain для fusion. CA3 в `ca3_only` и combined остался ниже resonance threshold и не дал cue. Полный отчёт содержит все позиции: [telemetry ablation JSON](runs/mesh_contextual_v3_p3_source_ablation_telemetry_20261127.json), [ограниченный журнал](runs/mesh_contextual_v3_p3_source_ablation_telemetry_20261127.log); probe: [six-source ablation](tools/probes/mesh_contextual_v2_p3_context_ablation.py). Peak `5.00 ГБ` при Job cap `5.16 ГБ`, elapsed `1.6 min`.

## 100. Сбалансированные старты: teacher-forced ranking против free-run (27.11.2026)

Шесть коротких примеров обучили три разных начальных BPE (` Cam`, ` H`, ` Fat`) по два раза каждый; ответы содержали по две точки. На двух проверенных формулировках вопроса первые gold-токены трёх ответных вариантов поднялись из диапазона rank `14 830…36 183` в диапазон `11…17`. Спайковый путь обновлялся на `82/82` токенах, ненулевые features также были на `82/82`; всего зарегистрировано `137` обучаемых токенов, `328` mesh-credit ticks и `6` записей эпизодов.

Несмотря на teacher-forced rank improvement, автономное поведение после обучения на обеих формулировках остановилось после двух точек (`..`, `sentence_boundary_control`). До обучения обе версии дали разные бессвязные 8-токенные последовательности до token budget. Это показывает, что стартовые слова запоминаются в teacher-forced оценке, но это не переносится в полезный autonomous continuation; вероятный отказ находится в динамике/переходе после первого выбранного токена либо в позиционном контексте, а не в неспособности поднять известный BPE в supervised rank. Два вопроса об одном факте и три answer surfaces не являются общей оценкой генерации.

Артефакт: [balanced-openers JSON](runs/mesh_balanced_openers_telemetry_20261127.json), [ограниченный журнал](runs/mesh_balanced_openers_telemetry_20261127.log), [probe](tools/probes/mesh_balanced_openers_probe.py). Checkpoint не загружался; elapsed `387.6 с`, пик `5.18 ГБ` при Job cap `5.35 ГБ`.

## 101. Четыре source-score пути и их ограничения (27.11.2026)

### Readout

`_language_token_components()` вычисляет `d_nmda`, затем `ReadoutMath.readout_components()` суммирует доступные компоненты: sparse `w_dend_out`; core `core_readout_gain * sparse(w_core_dend_out)`; SWR `1.15 * pole_similarity * sparse(w_swr_dend_out)` при cosine выше `0.90`; bank `router_residual_bound * tanh(bank_logits)`. Результат умножается на `ro.logit_scale`. Когда TDR включён, `candidate_cols` адресует readout-контекст ограниченным TDR shortlist; это не ограничивает output vocabulary temporal Mesh. Верхние 16 readout scores получают softmax-веса, token vectors суммируются и результирующий cue L2-нормируется. Следовательно, значение score управляет выбором направления cue, но после нормирования не задаёт его общую амплитуду.

### TDR

`TokenCandidateIndex.propose()` объединяет Pool A overlap-count rank, Pool B VSA-cosine rank и Pool C эпизодические votes. Контекстный score — сумма rank-весов `gain / (rank + 1)`, для Pool C учитывается `pool_c_prior`; это не вероятность токена. NE через `retrieval_budget_gain` меняет общий budget и размеры Pool A/B; размер Pool C ограничен отдельным cap. Pool C score (strength × DA multiplier) меняет ранжирование и admission Pool C, после чего TDR схлопывает исходные magnitude в reciprocal-rank contribution; собственный scale episode vote в итоговый TDR context score не переносится. По top-16 положительным контекстным score строится softmax-взвешенный token-vector cue; затем cue нормируется. TDR не выдаёт decoder whitelist и не добавляет token logits.

### Episodic / Pool C

DualHippocampus DHT recall возвращает IDs и retrieval scores; язык допускает recalled episode только при наличии CA3 prediction и matching language payload. Для эпизода strength вычисляется как clipped recall weight × positive CA3-pattern cosine × positive query cosine × prefix-recovery factor `1/(1 + decay*mismatch_count)`. До 16 continuation tokens получают score `strength * 0.85**offset`; duplicate token vote — максимум по эпизодам. Текущий `vta_da_burst` умножает все такие votes на `min(2, 1 + 0.5*burst)`. Это score евристического confidence/retrieval path, не калиброванная P(correct). В Mesh идёт его top-16 softmax-vector cue.

### CA3 trajectory / apical cue

Query нормируется и сравнивается cosine с CA3 poles; резонанс ниже `apical_min_resonance=0.985` не выбирает pole. Для cue требуется unique episode trace: позиция 0 берёт сам CA3 pole, последующие позиции — сохранённый response token vector. Вектор нормируется и умножается на measured resonance. Таким образом, в отличие от базовых источников, CA3 amplitude сохраняет resonance; при отсутствии уникальной/достаточно похожей trace cue отсутствует. В текущем one-pair held-out примере resonance был `0.357672`, cue не прошёл порог.

### Слияние и chemistry

Все доступные cues поступают до `CorticalSynapticMesh`: Mesh state нормирует и складывает syntax/query, предыдущий token, unit-normalized readout/episodic/TDR cues и resonance-scaled CA3 cue, после чего нормирует итоговый state. Mesh pattern становится единственным token-logit источником. В Mesh receiver ATP/ADO задают локальный gain; `p_release` — глобальный release gain; ACh меняет recurrent retention; NE вместе с ошибкой конкретной зоны меняет зональный gain. `readout_gain` присутствует в `_raw_neuromod_gains()`, но по текущему production call graph его потребителя нет. DA и NE влияют на создание Pool C/TDR кандидатных scores и budget, однако это не превращает их шкалы в сопоставимые reliability.

Runtime telemetry теперь помечает путь как `uncalibrated_unit_cue_passthrough`, `gate_applied=false`, `decoder_logit_path=false`. Эти поля отражают установленный контракт, а не измерение полезности. Код: [сборка контекстов и Mesh input](ziwago/organism/flat.py), [TDR score ranks](ziwago/cognition/language/tdr.py), [Pool C episode strength](ziwago/memory/dual_hippocampus.py), [readout channels](ziwago/cognition/language/parts/readout_math.py), [Mesh receiver](ziwago/cortex/moe_cortex.py).

## 102. Initial-state-matched trajectory reliability rows (scope corrected 02.12.2026)

Здесь ранее использовался schema `ziwago.mesh_source_reliability_pairs.v1`. Условия начинали с одного initial runtime state/RNG и проходили один gold-prefix token loop, но target-step state не восстанавливался перед каждым source-on/off сравнением. После первого шага recurrent trajectories расходились. Поэтому 32 строки (8 позиций × 4 источника) являются teacher-forced trajectory outcomes относительно `mesh_only`, а не парными same-target-state вмешательствами. Изоляция pretarget features от labels сохраняется, но она сама по себе не устраняет расхождение скрытого состояния.

Для одного ранее снятого eight-position report сформировано 32 парных строки — по 8 на источник. `delta_nll_off_minus_on > 0` означает улучшение от включённого источника. Средняя delta: readout `−0.0002173`, TDR `−0.00000477`, episodic `−0.00000477`, CA3 `0`. В отдельных позициях NLL улучшался: readout `3/8`, TDR `3/8`, episodic `5/8`, CA3 `0/8`; ранги улучшались соответственно `2/8`, `2/8`, `4/8`, `0/8`. Средние эффекты близки к нулю или ухудшают NLL, а неоднородные локальные результаты не дают надёжной source reliability.

Первоначальный readiness отказывал в fit из-за одной prompt group, отсутствия disjoint split и outcome variation. После проверки динамики добавлено более раннее условие: target-step state должен быть восстановлен между ветвями. Строгий v2 readiness отклоняет все старые строки как trajectory-level (`target_state_not_matched`). Production inference не менялся: live calibrated gate нет; readout/TDR/episodic сохраняют прежний unit-cue path, CA3 — resonance-scaled path. Следующий набор должен сравнивать source-on/off на одном восстановленном pretarget snapshot, а не только начинать последовательные прогоны из общего начального состояния.

Артефакты: [парные строки и readiness](runs/mesh_source_reliability_pairs_20261127.json), [сборщик](tools/probes/build_mesh_source_reliability_pairs.py), [schema/readiness code](ziwago/evaluation/mesh_source_reliability.py), [six-arm probe](tools/probes/mesh_contextual_v2_p3_context_ablation.py). Адресный контрактный тест: `tests/test_mesh_source_reliability_contract.py` (`4 passed`).

## 103. Source effects across 12 teacher-forced trajectories (scope corrected 02.12.2026)

Расширенный probe начинал каждое условие из одинакового initial runtime state/RNG, затем выполнял source-specific gold-prefix trajectory. Fit/evaluation были разделены на уровне семей, но target-step state не восстанавливался между source-on/off arms. Поэтому эти значения измеряют накопительный эффект разных траекторий и **не являются** калибровочными парами `P(source_on improves this target | current pretarget state)`. Прогон охватил 259 ответных BPE-позиций в 12 families и создал 1 036 rows. Checkpoint не загружался; использовалось короткое обучение на одном отдельном Dolly pair, line 3.

`delta_nll_off_minus_on > 0` означает, что source-on trajectory дала меньший target NLL, чем `mesh_only` trajectory, на той же gold-prefix позиции. Агрегаты:

| Источник | Средняя ΔNLL | NLL лучше / хуже / равно | Rank лучше / хуже / равно | Cue доступен |
|---|---:|---:|---:|---:|
| Readout | `−0.00054967` | `128 / 130 / 1` | `128 / 118 / 13` | `259 / 259` |
| TDR | `−0.00024670` | `123 / 132 / 4` | `123 / 122 / 14` | `259 / 259` |
| Episodic | `−0.00046579` | `85 / 78 / 96` | `85 / 75 / 99` | `130 / 259` |
| CA3 | `−0.00031041` | `33 / 26 / 200` | `33 / 25 / 201` | `26 / 259` |

Разделение по fit/evaluation families тоже было trajectory-level:

| Источник | Fit mean ΔNLL (90 rows) | Evaluation mean ΔNLL (169 rows) | Примечание |
|---|---:|---:|---|
| Readout | `+0.0000373` | `−0.0008623` | Знак эффекта поменялся |
| TDR | `−0.0004533` | `−0.0001367` | Среднее ухудшение в обеих частях |
| Episodic | `−0.0009176` | `−0.0002252` | Cue: `90/90` fit, `40/169` evaluation |
| CA3 | `0` | `−0.0004757` | Нет cue в fit; 26 evaluation cue-позиций были только в `mountain_facts` |

Эти цифры нельзя интерпретировать как per-step reliability или причинный полезный prior. Offline logistic regression по trajectory labels не улучшила held-out prevalence baseline для readout (Brier/log-loss `+0.000353/+0.000710`) и TDR (`+0.000391/+0.000787`). Episodic Brier снизился на `0.09896`, но log-loss вырос на `1.12526` из-за чрезмерно уверенных ошибок на `mountain_facts`; CA3 не был fit-абелен из-за единственного класса в fit. Этот результат оставлен как exploratory trajectory analysis, не как калибратор.

## 104. Исправление причинного контракта для source reliability (02.12.2026)

`evaluation_context()` снимал и восстанавливал runtime вокруг целого условия, а `_context_trace()` последовательно проходил все позиции. Поэтому `mesh_only` и source-on начинали одинаково, но recurrent state расходился внутри ответа. В 12-family отчёте CA3 cue был недоступен на 35 из 61 позиций `mountain_facts`, однако CA3 trajectory меняла Mesh pattern по всей последовательности. Это накопленная история, которую прежние per-position rows не различали.

Contract schema повышена до `ziwago.mesh_source_reliability_pairs.v2`. Legacy trajectory builder теперь выставляет `same_state=false`; `assess_source_reliability_fit()` блокирует такие rows с `target_state_not_matched`. Добавлен `build_target_step_source_pairs()`: он принимает пары только при совпадающем `pretarget_state_id` и явном подтверждении восстановления того же snapshot перед обеими ветвями. Offline evaluator отказывается читать v1 и trajectory rows. Старые JSON отчёты сохранены как evidence, но их строки переклассифицированы как initial-state-matched trajectories. Target-step probe выполнен; результаты и ограничения приведены в §105.

Адресные проверки контракта: `6 passed`; `py_compile` и `git diff --check` прошли. Калибратор и production gate остаются выключенными до корректного target-step сравнения.

## 105. Shared-target-state source ablation (02.12.2026)

`tools/probes/mesh_source_reliability_stepwise.py` проверил четыре источника на 12 независимых семантических prompt families: 6 fit и 6 evaluation. Для каждой позиции общий gold-prefix проход создавал snapshot непосредственно перед target; all-source и каждое all-source-minus-one-source условие восстанавливали тот же snapshot и RNG. Получено 36 target-позиций × 4 источника = 144 парных вмешательства, 180 branch restores. Сравнение — локальное влияние текущего cue на target NLL/rank при общем префиксе; это не free-run и не измерение полезности ответа в обычном `chat()`.

| Источник | Пар | Средняя ΔNLL (off − on) | NLL лучше / хуже / равно | Rank лучше / хуже / равно | Cue доступен |
|---|---:|---:|---:|---:|---:|
| Readout | 36 | `−2.17e−6` | `5 / 18 / 13` | `7 / 23 / 6` | `36 / 36` |
| TDR | 36 | `+2.28e−6` | `13 / 12 / 11` | `15 / 14 / 7` | `36 / 36` |
| Episodic | 36 | `+5.06e−6` | `11 / 9 / 16` | `14 / 8 / 14` | `24 / 36` |
| CA3 | 36 | `−5.00e−8` | `0 / 1 / 35` | `1 / 1 / 34` | `2 / 36` |

Положительная ΔNLL означает, что cue-on снизил NLL. Эффекты малы и разнонаправленны: readout в целом слегка ухудшил NLL/rank; TDR и episodic дали небольшое среднее улучшение NLL, но без устойчивого выигрыша по всем позициям; CA3 почти всегда отсутствовал. При недоступном текущем cue ни один из четырёх источников не изменил target outcome. Это подтверждает локальный причинный путь cue → Mesh → decoder score и не показывает скрытого влияния выключенного cue на этот шаг.

Ограничения: на источник есть только 18 fit и 18 evaluation пар (по три выбранные позиции на family), поэтому этого недостаточно для оценки устойчивой калибровки или production reliability. Schema readiness не пройдена для CA3: в fit-группах его outcome имеет один класс (`fit_outcome_has_no_class_variation`); общая `fit_ready=false`. Калибратор не обучался, cue gain/fusion и decoder logits архитектурно не менялись, production gate выключен. Прогон был без checkpoint, с коротким обучением на одной Dolly-паре (34 target BPE, 25 SNN token updates); измерения не подтверждают полезную генерацию и не переносятся автоматически на обученный checkpoint.

Адресные контракты: `tests/test_mesh_source_reliability_contract.py` — `6 passed`. Артефакты: [target-step report](runs/mesh_source_reliability_stepwise_20261202.json), [run log](runs/mesh_source_reliability_stepwise_20261202.log), [probe](tools/probes/mesh_source_reliability_stepwise.py). Run: 406.545 s; peak 6.25 GiB under 6.81 GiB Job Object cap.

## 106. SCCO-00: architecture stabilization (02.12.2026)

SCCO-00 зафиксировал границы изменения состояния перед SCCO: evaluation закрывает локальную пластичность и homeostatic scaling долговременных синапсов; исключительный выход проходит через тот же runtime rollback; ветви beam получают `u_syn`, `eligibility`, химию и RNG из parent snapshot; после VTE восстанавливается dynamic state выбранной ветви. Для evaluation `u_syn` и `eligibility` клонируются как volatile runtime-состояние, потому что их временное изменение должно откатываться, но не классифицироваться как мутация долговременного веса. Остальные большие learned matrices остаются в лёгком version-guarded snapshot: неожиданный in-place update предварительно восстанавливается из дискового before-image и завершает evaluation диагностической ошибкой.

Runtime serializer сохраняет Python-object aliases/cycles и не использует `copy_()` с source-тензором, который мог быть изменён более ранним restore. Текущие атрибуты переживают неполные старые snapshots; строгая очистка применяется только к явному exact rollback. Продолжение генерации адресуется с абсолютной позиции после prompt/префикса.

`SixDialogCorporaStreamer` теперь ведёт абсолютный cursor до `(file, batch, row, pair)` для UltraChat/PersonaChat и `(line, pair)` для PersonaMem/NPC; OASST2 продолжает хранить pair offset внутри дерева, Cornell — внутри conversation. Эти малые курсоры включены в runtime snapshot отдельным необязательным полем `dialog_streamer_state`, не сериализуя читатели и process pool. Старый snapshot без поля оставляет действующий cursor как есть.

Миграция матричного `u_slow` теперь распознаёт только состояние `FusiZenkeCascadeMetaplasticityShield` с параметрами его схемы и семантикой `magnitude_v1`; одноимённые поля других модулей не переписываются. Обучающая provenance содержит content-derived `pair_id` и статус `observed` / `partially_trained` / `fully_trained`. Последний означает, что все запрошенные локальные модули сообщили хотя бы одно обновление для пары, и не означает mastery.

Исходный targeted run: 122 passed, 1 старый тест химического reference-map deselected; `py_compile` passed. Follow-up 06.12.2026 закрыл ложный отказ evaluation на transient cortical eligibility: вся beam/evaluation-state suite прошла (**19 passed**, пик 1.61 GiB); свежий production probe завершился `status=ok`, active experts `[9, 1]`, `spike_count=0`, restored `chemistry_tick=0` (пик 4.48 GiB при лимите 6.26 GiB). Нулевые спайки относятся к новому необученному организму в диагностическом probe и не являются результатом оценки генерации. Логи: `runs/scco00_beam_eval_full_20261206.log`, `runs/eval_production_probe_eligibility_20261206.log`, `runs/eval_eligibility_rollback_20261206.log`, `runs/eval_integrated_tick_rollback_20261206.log`. Точные файлы, команды, compatibility scope и legacy failures описаны в [SCCO-00 report](docs/SCCO_00_STABILIZATION_REPORT.md). Большой исторический checkpoint этим срезом не загружался, full suite и качество весов не оценивались.
## 107. SCCO-00: training filters and observed-data provenance (03.12.2026)

### Причина потери обучающих примеров

Файл `runs/scco36_language_training_20261203/data/train.jsonl` содержит 300 строк, 345 545 байт; его SHA-256 `44f61781226b62f621008ee6d93e17e74e657796f3b97f9b6daa1cd763611028` совпадает с `source_hashes.training` в отчёте `runs/scco36_language_training_20261203/output/v20_training_progress_1796302497934566400.json`. Отчёт содержит 6 952 **принятых** BPE-токена, 230 `rejected_records`, 52 обученные дендритные пары и 18 пар, переданных организму, но заблокированных нулевым физиологическим `f_mod`. Получилось, что до внутреннего plasticity gate дошли только 70 из 300 строк; 230 отказов старый отчёт не распределил по причинам, поэтому точную долю каждого фильтра задним числом восстановить нельзя.

Старый путь в `run_ziwago_v19.py` последовательно применял к строке структурную проверку, эвристику `evaluate_grammar_and_artifacts`, `DynamicNeuromodulatoryBCMGate.accepted`, а затем `SourceGroundingAuthority.ground`. Любой отказ увеличивал один общий счётчик и прекращал обучение строки. Grammar эвристика и novelty-гейт тем самым работали как жёсткие data-admission фильтры. `ground()` вызывался после `add_record()` той же пары; это допускает self-ground через `evidence_kind=source_text`, уже воспроизведённый в `runs/p0_training_authority_self_grounding_20261121.json`.

Отдельный offline-аудит того же корпуса дал 132 ответа с `grammar_coherent=false`, но это число не равно production-отказам grammar: в production перед эвристикой применялась структурная проверка, а старый отчёт не сохранял разбиение отказов. Эти данные подтверждают наличие фильтра, но не позволяют распределить все 230 отказов без исходного per-row telemetry.

### Исправленный контракт

В `run_ziwago_v19.py` admission теперь отказывает только по структуре, нужной для токенового обучения: пустой prompt, длина response вне допустимого диапазона, либо встроенный EOS. Grammar coherence, BCM novelty и grounding вычисляются и записываются как диагностика; они не отсекают наблюдённую обучающую пару. `rejected_records` теперь означает только структурные отказы, а `training_admission` отдельно пишет число строк, причины структурных отказов, grammar flags, «BCM gate would close», grounding **до** ingest, число переданных организму строк и физиологически заблокированные пары.

`DynamicNeuromodulatoryBCMGate.evaluate_neuromodulatory_gate()` по-прежнему принимает аргумент `grammar_ok` для совместимости, но он возвращается как диагностическое поле и не обнуляет novelty/BCM-вычисление или обновление centroid и theta. `accepted` здесь означает только открытое novelty-окно, не достоверность и не допуск строки.

Предел этой правки: `gate_prob`/BCM novelty пока не управляет скоростью или качеством обучения — для него нет измеренного reward-target/калибровочной цели. Мы убрали его ошибочную роль «пропускать или выкидывать строку», но не заменили новым ручным множителем. Следующий шаг химической интеграции должен калибровать связь novelty/surprise → локальная пластичность на одинаковых парах и телеметрии обновления, отдельно от truth/grammar acceptance.

Перед записью в `SourceGroundingAuthority` проверяется только уже существовавшая поддержка; результат не блокирует обучение. Текущая пара затем сохраняется с `status=observed`. `flat.py` использует такой же статус в `language_memory_records`; наблюдение не считается подтверждённым источником при последующем grounding. Обычная генерация не получила новый фильтр: grounding остаётся passive diagnostic, а decoder остаётся источником токенов.

`ziwago_assistant.py::teach_multi_sentence_episode()` переведён на тот же принцип: grammar, novelty и source-grounding остаются в отчёте, но не блокируют обучение предложения; записанный текст помечается как `observed`.

### Что остаётся отдельной проблемой

Те же исторические 18 пар были уже допущены runner'ом, но не получили dendritic/spiking/BA44/onset/hippocampal обновления, потому что измеренный `f_mod` был равен 0 при фазе `awake`. Сохранённая blocked-запись показывает `ado=0.6023`, `ox=0.8865`, `atp_mean=0.6428`, `f_mod=0` и `awake=true`; она не содержит `process_s` и `vlpo`, поэтому точный физиологический множитель, закрывший `f_mod`, задним числом не устанавливается. Код `PhysiologySystem.f_mod()` использует `process_s`, энергетический пул и фазу, а естественный переход в NREM требует совместного условия по давлению сна, VLPO и orexin (`ziwago/organism/physiology.py`). Это отдельное закрытие физиологического окна при ещё бодрствующей фазе, а не grammar/BCM/grounding data filter. Исправление admission не подменяет химический гейт и не объявляет эти 18 примеров обученными; новый прогон должен показать, приводит ли дальнейшая естественная динамика и сон к разблокировке. `sleep_cycles=0` в старом запуске означает, что текущий отчёт не доказывает консолидацию после сна.

Слабая генерация также не объясняется только admission: свежий трёхпримерный from-scratch probe сохранил mesh event path, но свободный ответ схлопнулся в `,,,`; цель ` Tokyo` была в словаре, однако имела ранг 48 (`runs/scco36_language_training_20261203/target_rank_3pair_20261203.log`). Новое обучение с более широким допуском проверит, сколько из прежнего провала было вызвано голоданием данных; оно пока не выполнялось.

### Регрессии

Добавлены проверки, что грамматика/BCM/grounding не меняют структурное решение допуска, структурные ошибки по-прежнему отклоняются, `grammar_ok` не меняет BCM-состояние, а запись `observed` не может grounding-проверить сама себя. Изменён тест provenance ledger на новый статус `observed`. Источники: `tests/test_v22_run_ziwago_v19.py`, `tests/test_v19_research_modules.py`, `tests/test_second_package_review_regressions.py`, `tests/test_v19_spiking_language.py`.

Проверка 03.12.2026: `py_compile` для изменённых Python-файлов прошёл; ограниченный сфокусированный pytest этих регрессий — **27 passed за 6.42 с**, пик памяти **1.67 ГБ** при лимите **3.98 ГБ** (`runs/scco36_language_training_20261203/output/admission_regressions_full_focused.log`). Полный корпус после изменения и полезная генерация ещё не переоценивались; предыдущий полный from-scratch запуск занял 98.7 мин и завершился ошибкой read-only evaluation rollback, поэтому он не даёт post-fix acceptance.

## 108. SCCO-00: транзакционный rollback evaluation (03.12.2026)

Предыдущая реализация `evaluation_context()` в `ziwago/organism/flat.py` сохраняла тензоры размером от 1 МиБ ссылками, чтобы не создавать RAM-копию крупных матриц. После evaluation она проверяла `_version` уже **после** восстановления и при изменении выбрасывала общий `RuntimeError`; такое сообщение не показывало путь тензора, а ссылка в лёгком снимке сама по себе не могла вернуть старые данные.

Теперь путь каждого version-tracked тензора связывается с деревом runtime-снимка. До rollback фиксируются имя пути, shape, dtype и изменение версии. Перед evaluation содержимое только крупных отслеживаемых тензоров потоково записывается во временный бинарный резерв с блоками до 8 МиБ; RAM-клон крупной матрицы не создаётся. Если крупный тензор изменился, обычный runtime-снимок восстанавливает динамические поля, затем изменённые большие тензоры возвращаются из дискового резерва и проверяются по значениям. После успешного восстановления evaluation завершается диагностической ошибкой с точными путями, чтобы мутация не считалась приемлемой; временный резерв удаляется и при штатном выходе, и при исключении.

Адресная регрессия в `tests/test_v22_beam_state_isolation.py` искусственно меняет 1-МиБ тензор и поднимает исключение внутри evaluation: проверены имя тензора в диагностике и точное восстановление значения. Существующий тест отдельно проверяет rollback малых динамических состояний и `u_syn`.

Сопутствующая P1-проверка продолжения не обнаружила ошибки индекса позиции в production: `_synthesize_neural_beam_search()` начинает с `position_offset=len(initial_role_state_ids)`, а затем использует `position_offset + local_pos`. Тестовый stub не выставлял обязательный `last_spike_nonzero=True`, поэтому ветвь корректно завершалась как `no_mesh_event` после одного шага. Stub теперь моделирует ненулевое событие Mesh; проверка подтверждает позиции `[3, 4]` для трёх уже имеющихся токенов и бюджета продолжения в два токена.

Адресный `pytest` с локальным `--basetemp` прошёл: **13 passed** в `tests/test_v22_beam_state_isolation.py`; `py_compile` и `git diff --check` также завершились с кодом 0. Ограничение измерения: диагностический полный тик на свежем организме был запущен только через `tools/limited_run.py`; процесс безопасно остановился при лимите 4.16 ГБ во время построения runtime-снимка, до первого тика. В тот момент свободно было около 4.4 ГБ, поэтому повторная загрузка 2.1-ГБ кандидата не выполнялась. Имя тензора, вызвавшего исторический 98.7-минутный отказ, пока не установлено; следующее evaluation при достаточном свободном RAM теперь выдаст его путь и предварительно восстановит данные. Текущая проверка подтверждает rollback-контракт на адресном случае, но не пост-тренировочную полезную генерацию и не полный corpus acceptance.
## 109. V2 core audit: neuron.py + synapse.py (04.12.2026)

### Подтверждено и исправлено

| Дефект | Изменение |
|---|---|
| GenesisSynapse.learn() мог менять веса и следы при learning_enabled=False | Read-only guard теперь стоит до любой мутации; проверены также прямой setter весов, гомеостаз, обе формы консолидации, iSTDP и структурные операции |
| Homeostatic scaling и консолидация затрагивали HARD/pinned-связи | Добавлена единая маска защищённых рёбер; гомеостаз масштабирует только изменяемые связи, tagged capture пропускает защищённые, консолидация сохраняет их w_slow и w_fast |
| GenesisSynapse.consolidate() добавлял к медленному весу tag-boost, но снимал только factor от быстрого | Из быстрого веса теперь вычитается фактически применённый перенос. SHY остаётся отдельным явным уменьшением; перенос в SOFT ограничен v_max_soft |
| Прунинг оставлял eligibility, tag и SI/HetSyn-состояние; повторное создание ребра могло наследовать прошлый опыт | Общий _reset_edge_state() очищает реберные следы, счётчики и PNN-состояние при удалении и повторном создании; для нового HetSyn-ребра устанавливается исходный tau_syn_het из конфигурационной шкалы |
| learn() вычислял outer(mean(error), mean(input)) и создавал искусственные межпримерные связи | Текущая коактивация теперь усредняет парные произведения внутри примера; проверки раздельных примеров показывают нулевое ложное изменение |
| Кальциевое затухание Эйлером могло стать отрицательным при dt > tau_ca | Используется точное экспоненциальное затухание; last_scco_ca_removed создаётся как измерение на каждом шаге |
| OU-обновление могло получить отрицательный коэффициент удержания при большом dt | Используется экспоненциальное удержание и дискретный шумовой член, совпадающий с прежним малым-шаговым масштабом |
| Локальная ошибка считалась с уже обновлёнными theta/ip_gain | Предсказание rate_d/rate_da использует эффективный порог и gain того же шага, на котором вычислялся спайк |

Изменены ziwago/core/neuron.py, ziwago/core/synapse.py,
tests/test_calcium_metabolic.py и добавлен
tests/test_v2_core_neuron_synapse_contracts.py.

### Проверки

py_compile прошёл. Адресный набор для нового контракта, P0-гомеостаза,
локального кредита, tagged audit, replay qualification и кальциевой регрессии:
37 passed. Это не полный pytest, не проверка всей генерации и не обучение.

### Ограничения, оставленные до анализа runtime и контроллера

* z_pre/z_post и eligibility остаются общими для batch, а не имеют отдельного состояния каждой независимой траектории. Текущая правка устраняет ложное произведение средних на одном шаге, но не делает многотиковые batch-ветви независимыми.
* advance_time() не принимает уникальный tick_id; повторный вызов нельзя отличить от следующего физического тика. Источник часов и порядок обновления должны быть согласованы с контроллером, а не заданы локально в GenesisSynapse.
* u_syn всё ещё расходуется в учебном пути, а drive() не является владельцем consume-STP. Перенос расхода на передачу зависит от частоты вызова drive, batching и fork-семантики; его следует делать вместе с runtime-state контрактом.
* istdp_vogels() защищён от read-only и HARD-обновлений, но всё ещё использует текущие средние спайки вместо согласованных временных следов. Вызов метода в production-пакетах не найден; его формулу и wiring рассматриваем вместе с маршрутом ингибирования.
* `GenesisSynapse.evaluation_volatile_tensors` включает `u_syn` и `eligibility`: оба копируются в read-only evaluation snapshot и восстанавливаются при выходе. Адресные тесты покрывают временную запись eligibility внутри контекста и интегрированный cortical tick. В других snapshot-режимах проверяется отдельный контракт: лёгкая ветвь включает eligibility, а исключает только явно перечисленные крупные structural traces при замороженной пластичности.
* refractory в USNeuronCfg задан в тиках. Его перевод в миллисекунды отложен до определения общего tick-контракта; аудит одного neuron.py недостаточен, чтобы выбрать единицу для всех владельцев времени.
* Не менялись мгновенная модель передачи, знаковый контракт GABA, задержки событий, анатомическая разметка branch_kernel, режим eligibility при f_mod=0 и производительность плотных матриц. Для этих решений сначала требуется связать синапс с владельцем передачи, часов и дендритной геометрии.

## 110. V20 runtime audit: спайки, cold state, evaluation и память (04.12.2026)

### Подтверждено и исправлено

| Участок | Исправление и причинный эффект |
|---|---|
| Межколоночная передача | `SparselyGatedCorticalMoE._previous_tick_col_spikes()` допускает в маршрутизацию и рекуррентные коннекторы только событие с отметкой ровно предыдущего cortical tick. `_last_col_spikes` остаётся диагностикой последнего ответа; старое событие больше не подаётся как новое. При неактивной колонке локальный `_last_s` очищается после снимка событий текущего тика. |
| Cold State | `CorticalColumn.advance_idle()` делегирует старение своему нейрону, дендриту, астроциту и LFP. Нейрон продвигает `v_s/v_d/v_a` с разными τ, `refr` по `cfg.dt`, Ca²⁺ и ALIF/M-токи по их шкалам; не создаёт спайки. Дендрит гасит ветвевой потенциал/плато и старит bAP; PV/SST/VIP, Astrocyte и LFP тоже затухают. Уже внешне продвигаемые `u_syn/z_pre/z_post`, ATP и adenosine повторно не трогаются. |
| Branch snapshot | Лёгкий MoE-снимок теперь включает `w_pv_in` и `w_sst_in`: обе матрицы малы относительно синаптических весовых матриц, но первая менялась HomeostaticController, а вторая может обучаться локально. Переключение ветви восстанавливает их значения вместе с динамикой колонки. |
| Evaluation и гомеостаз | `HomeostaticController.regulate(..., allow_weight_updates=False)` сохраняет переходные `u_syn`/метаболические изменения, но блокирует долговременные `w_pv_in` и медленное `w_slow`. Интегрированный тик закрывает запись при `training_active=False` или выключенных флагах обучения. `wnorm_every` теперь накапливает физическое время через `_wnorm_elapsed_ms`, а не число вызовов. |
| Продолжение ответа | Выбранный beam второго предложения теперь восстанавливается через `_commit_continuation_beam()` до добавления продолжения к тексту. Состояние организма и выданные токены относятся к одной выбранной траектории. |
| Гиппокамп | `Hippocampus.step(learn=False)` больше не запускает DG-neurogenesis и не пополняет долговременный `dg_usage`, используемый для последующего отбора гранул. Код DG и извлечение при этом доступны. |
| Верхняя evaluation-обёртка | `ZiwagoOrganism.evaluation_context()` балансирует глубину при ошибках снимка/входа и восстанавливает верхнее состояние при исключении. `generate_genesis_response()` явно прокидывает только поддержанные режимы (`enable_multi_hop`, `enable_active_inference`, `enable_episode_chain`, `role_filler_bindings`); произвольные kwargs не принимаются. |
| VolumeTransmission | Химические состояния не усредняются между batch-траекториями: при fork поле родителя клонируется по batch, далее поля обновляются независимо. Невозможность схлопнуть живой batch завершает вызов `ValueError`; `_match_batch_state` сначала проверяет все поля и только затем меняет объект, поэтому ошибка позднего поля не оставляет частично расширенное состояние. Локальный 2-AG имеет вычтенную resting baseline; NO нормируется по каждой траектории. |
| Пауза коры и SON | `MoECortexOut.zone_spikes` несёт спайки именно текущего cortical tick. Оба production-вызова SON используют этот выход, а диагностический `_last_col_spikes` больше не трактуется как текущая firing rate. Пропущенный внешний clock-интервал один раз старит внешние синаптические состояния через `dt_ms = missed_ticks * cfg.dt`; пропущенный интервал не создаёт обучение и weight decay. При cold advancement обновляются астроцитарные `stp_gain` и `theta_ca`, локальные activity-statistics релаксируют на тихом интервале и разрывают старую пару лагов. |
| Пластичность/передача | При внешнем synaptic clock `u_syn` расходуется при пресинаптической передаче независимо от наличия постсинаптического спайка и от режима обучения. `tag`, `eligibility`, `spine_age`, `spine_health`, `het_trace` заморожены, когда `plasticity_enabled=False`. |
| Критичность и retrieval | Неудачная свежая MR-оценка сбрасывает `sigma_hat_ready` (и готовность отдельной зоны), чтобы последнее валидное число не продолжало управлять контроллером. `modality_codes()` по умолчанию строит DG-код без записи в долговременный `dg_usage`; явное обучение может запросить usage через `track_usage=True`. |

### Проверки

Изменены `ziwago/core/neuron.py`, `ziwago/core/dendrite.py`, `ziwago/cortex/astrocyte.py`, `ziwago/cortex/lfp.py`, `ziwago/cortex/column.py`, `ziwago/cortex/moe_cortex.py`, `ziwago/chemistry/volume.py`, `ziwago/memory/hippocampus.py`, `ziwago/homeostasis/controller.py`, `ziwago/organism/integrated.py`, `ziwago/organism/flat.py`, `ziwago/organism_core.py` и соответствующие адресные тесты.

Для базовой версии §110 ранее были записаны 125 passed за 6.78 с. После независимого review сначала прошли шесть адресных файлов (148 passed); затем в прогон добавили beam-isolation и transactional-credit suite. Итоговый набор из восьми файлов: **174 passed за 9.94 с**, пик памяти **1.65 ГБ**, лимит Job Object **2.69 ГБ** (`runs/v20_runtime_audit_fixes_20261204_extended_final.log`). `py_compile` прошёл для всех затронутых Python-файлов. Полный pytest, обучение, checkpoint-generation и quality acceptance не запускались.

### Границы и решения, оставленные открытыми

* Cold State — причинное аналитическое приближение, не математически тождественное плотному исполнению всей связанной 3-компартментной системы. OU-шум в пропущенном интервале следует условному среднему; фоновый Poisson-вход, нелинейный соматический ток и полная внутренняя dynamics не проигрываются покадрово. Проверки устанавливают корректное старение нужных полей, но не равенство траекторий dense-vs-cold.
* `w_pv_in` пока остаётся общим массивом для ингибирующего веса и homeostatic adjustment в обычном обучении. Evaluation и ветви теперь защищены; разделение `w_pv_learned × G_SOC` требует отдельной миграции владельца и обучающего контракта.
* Счётчик `wnorm_every` мигрируется как физическая длительность `wnorm_every * regulation_reference_dt_ms`. Изменение cadence теперь проверяется сравнением одинакового elapsed time; старые значения `_tick` используются только для первичного переноса неинициализированного таймера.
* Аттракторный `attract_dur > 200 ms` по-прежнему требует непрерывного бинарного firing; audit не дал основания выбрать новую tau/порог для activity EMA. `VolumeTransmission.ltp_field()` также сохраняет max-нормировку NO, поэтому абсолютная интенсивность NO-гейта пока теряется; требуется рецепторная шкала с измеренным полу-насыщением.
* `DualHippocampus`-ThetaClock в режиме `token` продолжает шагать на каждом вызове `tick()`, а внутренний hippocampal oscillator использует отдельный `gamma_slot_ms`. Сведение к одним часам требует решения, что является биологическим тиком, а что событием фиксации токена.
* Передача `p_release`, локального 2-AG, NO и химических выходов между `IntegratedOrganism`, `CorticalColumn`, `USNeuronPool` и synapse ещё требует рецепторно-по-рецепторной проверки, чтобы отличить допустимое действие на разные синапсы от двойного применения к одному событию.
* Findings по `NeuroChemistry` в `chemistry/modulators.py` не переносились автоматически на production: действующий `OrganismPhysiology.advance()` имеет отдельные фазический/тонический DA и собственные часы.

Артефакты сфокусированной проверки: `runs/v2_runtime_audit_focused_final.log` и `runs/v2_runtime_audit_wrappers.log`.

## 111. Независимый runtime review: адресные исправления и ограничения (04.12.2026)

Источник: `review_inputs/independent_runtime_review_20261204.txt`. Review был статическим; здесь выполнена сверка замечаний с рабочим деревом, внесены безопасные исправления и запущены адресные регрессии. Старые выводы о полезности генерации не пересматривались.

### Исправлено после сверки

| Finding | Реализация и регрессия |
|---|---|
| A.2 — старые спайки доходили до SON | `MoECortexOut.zone_spikes` передаёт активность текущего такта; оба production-вызова SON читают этот сигнал, а не диагностический `_last_col_spikes`. Тест проверяет нулевую активность уснувшей зоны при ненулевом старом кэше. |
| A.3/A.4 — синаптические часы отставали при clock gap | `MoECortex.step()` один раз продвигает синаптический elapsed-time на `missed_ticks * cfg.dt`; пропущенный промежуток не запускает обучение или decay долговременных весов. В v20 зафиксирован контракт `cfg.dt == 1.0 ms`; произвольный legacy dt для этого внешнего clock-пути не заявлен. |
| A.5.1/A.5.3 — производное состояние астроцита и локальные статистики оставались старыми | После idle-advance синхронизируются `stp_gain` и `theta_ca`; локальная статистика затихает на elapsed silent interval и разрывает устаревшие lag-1/lag-2 пары. Это аналитическая O(1)-аппроксимация, а не точное воспроизведение каждого плотного тика. |
| B.2 — inference мог записывать долговременный гомеостаз | `allow_weight_updates` требует также `training_active`; inference сохраняет переходные физиологические изменения, но не делает долговременную запись `w_pv_in`/`w_slow`. Добавлен тест на фактический аргумент вызова из `IntegratedOrganism.tick()`. |
| C.2 — исключённые обучающие следы менялись при branch rollout | `plasticity_enabled=False` замораживает `tag`, `eligibility`, `spine_age`, `spine_health`, `het_trace`. При этом `u_syn` остаётся динамическим и ветвевым, а `z_pre/z_post` стареют как временные следы. |
| C.4 — устарели описание snapshot и оценка памяти | `AGENTS.md` §8.3 теперь явно помечает 16.11 замеры как исторические. При сохранении `u_syn` и `eligibility` расчёт по примеру 48 матриц 1024² float32 равен около 384 MiB; это оценка формы, реальный размер/RSS текущего snapshot не измерялся. |
| D.2 — retrieval увеличивал `dg_usage` | `modality_codes()` по умолчанию не пишет usage; read-only retrieval вызывает его с `track_usage=False`. Добавлен тест на сохранение счётчика. |
| F.1 — старая σ̂ оставалась control-ready после невалидной новой оценки | `sigma_hat_ready`/`zone_sigma_ready` сбрасываются при `None`, прежнее численное значение остаётся только для истории. Добавлен valid→invalid регрессионный тест. |
| F.3 — slow scaling зависел от количества вызовов | `wnorm_every` переводится в elapsed time `_wnorm_elapsed_ms` с явным legacy migration от `_tick`; добавлена проверка одинакового физического интервала при cadence 32/64 ms. |
| F.4 — STP depletion зависел от post-spike и обучения | Для внешнего synapse clock ресурс расходуется на пресинаптическую передачу независимо от post-spike и `learn`; расчёт использует переданный presynaptic drive и структурную маску. Регрессия использует post=0 при активном presynaptic событии, weights и обучающие следы остаются постоянными. |
| E.2 — wrapper принимал неподдерживаемые kwargs | `generate_genesis_response()` имеет явный allowlist параметров; forwarding-тест проверяет только реально поддержанные режимы и `role_filler_bindings`. |
| VolumeTransmission — поздняя ошибка формы могла оставить batch частично изменённым | `_match_batch_state()` сначала проверяет/готовит все поля и применяет присваивания только после успешной валидации. Тест инъецирует неверную форму последнего поля. |

### Результат адресной проверки

Команда через ограничитель охватила восемь файлов — `test_v20_cortical_clock.py`, `test_homeostasis_review_regressions.py`, `test_v22_run_ziwago_v19.py`, `test_v22_memory_honesty.py`, `test_v22_multirate_criticality.py`, `test_volume_chemistry.py`, `test_v22_beam_state_isolation.py` и `test_transactional_credit.py`; **174 passed за 9.94 с**, пик памяти процесса **1.65 ГБ**, предел Job Object **2.69 ГБ**. Первичный запуск выявил aliasing-ошибку при in-place операции над broadcast view; её исправили out-of-place вычислением. Расширенный прогон также выявил неполный fake cortical output в двух beam-тестах после добавления обязательного `zone_spikes`; фикстуры обновлены. Старые проверки следов и медленного scaling выровнены с read-only и elapsed-time семантикой.

### Не исправлено и почему

* C.5: `last_token_evidence_trace`, `_last_tdr_report`, `_last_pool_c_meta`, `_language_conflict_trace` и `last_chemistry_actuation` могут отражать невыбранную beam-ветвь. Сейчас это diagnostic side channel, не доказанный источник причинного изменения следующего токена; для устранения нужен единый branch ID и scoped ledger по всей beam-цепочке.
* B.4.1: сбой самого `load_v19_state()`/runtime restore может оборвать rollback после частичного восстановления. Внедрять второй rollback-механизм без компонентного fault-injection теста небезопасно; нужен отдельный транзакционный тест на отказе каждого restore-компонента.
* D.6: `attract_dur` всё ещё требует длительного непрерывного firing для ejection. Не вводили EMA/новый временной порог без сопоставления burst- и sustained-активности.
* D.7: NO теряет абсолютную амплитуду из-за max-нормировки; новый receptor half-saturation/effect curve требует калибровки, поэтому формула не менялась.
* A.5.2: пространственная диффузия астроцита на длинном idle-интервале остаётся приближённой; dense-vs-idle профиль не измерялся.
* D.4, D.8, F.2, F.5: batch-контракт всего организма, отдельные локальные химические эффекторные пути, интерпретация локальной критичности и объединение hippocampal clock требуют API/измеримого временного контракта, а не локальных констант.

## 112. Итерация I01 — нейронное ядро и дендритное дерево (04.12.2026)

Сверено с текущим рабочим деревом по аудиту `Ziwago v20 — углублённый помодульный аудит`, iteration 01. Архив ревью описывает исходную ревизию; ниже зафиксировано фактическое состояние после адресных правок.

### Исправленные причинные связи

| Finding | Фактическая правка | Регрессия |
|---|---|---|
| I01-F01 — reset отключал метаболический гейт | `USNeuronPool.enable_elif_metabolic_gate` и пороги защёлки теперь являются стабильной конфигурацией, а `reset_state()` пересоздаёт только динамическую маску. MoE включает механизм после создания колонок. Полный runtime snapshot v2 мигрирует v1-конфигурацию, а `apply_restore_migrations()` записывает изменённые колонки в `restore_migrations`; веса не меняются. | Создание свежего MoE, повторный reset, низкий ATP, загрузка v1-снимка с прежним `False`. |
| I01-F04 — bAP учитывался на тик позже | `DendriticTree.step()` сначала формирует возраст уже доступного предыдущего соматического события и применяет его к Ca-порогу в этом дендритном такте. Колонка по-прежнему передаёт `self._last_s`, поэтому нового same-tick цикла с soma нет. | Одиночный bAP против контрольного тика на пограничном напряжении ветви. |
| I01-F06 — смешивались единицы активности | Локальная активность использует `s∈[0,1]` и `clamp(rate_d / phi_max, 0, 1)` перед усреднением. Это убирает множитель масштаба `phi_max` из обратной связи `local_sigma → local_plasticity_gain`. | Перехват фактического аргумента локального регулятора и сравнение с нормированным выходом нейрона. |
| I01-F09 — SON читал устаревшую обучающую ошибку | `DendriticTree.last_somatic_fep_error` теперь имеет availability bit и очищается при inference/reset/idle. `MoECortexOut.zone_prediction_error` несёт текущий зональный `|s − rate_d/phi_max|`; оба production-вызова SON читают именно этот сигнал. Continuous gate и Bio-RWKV также используют текущий residual; `mean_somatic_fep_error` остаётся отдельной training-only метрикой. Новое поле availability входит в ветвевой snapshot, а старые объекты мигрируют как unavailable. | Переход старой ошибки в inference и проверка текущего значения в output/SON helper. |
| I01-F10 — batch создавал межпримерные корреляции | `DendriticTree.learn()` вычисляет произведения error×branch activity, error×input и apical error×plateau внутри каждого образца, затем усредняет обновления. Проверяется совпадение batch-размеров. | Антикоррелированные пары, для которых среднее внутрипарных произведений равно нулю. |

### Уточнённые контракты и ограничения

* I01-F02: down-phase — защёлка выходной активности, а не пропуск вычислений. Компартменты, conductance и noise уже вычислены к моменту маскирования спайка. Исторический `cum_gated_energy_saved` оставлен ради совместимости, но считает накопленную долю gated-нейронов, а не джоули или FLOPs.
* I01-F05: короткая абляция двух одинаковых пулов подтвердила контракт текущей реализации: `ip_gain` изменяет `phi()/rate_d` и ошибку, но не первый физический `v_s/spike`. Прямое включение `ip_gain` в соматическое уравнение не добавлялось.
* I01-F13: `USNeuronCfg.v_reset_drop` остаётся legacy-полем для совместимости; работающий reset вычисляется из `theta` и `E_L` в `USNeuronPool.step()`.
* I01-F14: «7 уровней» не является семью последовательными нелинейными слоями: это K ветвевых каналов и одна нижнетреугольная матрица каскадного смешивания при K≥5. Докстринг исправлен.

### Не менялось без измерительной опоры

* I01-F03: production-центрирование тонического basal drive не включалось. Нужна парная оценка базовой проводимости, прироста от входного паттерна и различимости сигналов на одинаковых состояниях; существующий opt-in тест этого не устанавливает для обученного организма.
* I01-F07/F08: апикальная деполяризация, teaching error колонки и внутренний FEP-predictor дерева имеют разные определения. Смена цели обучения без согласованного сигнального контракта не выполнялась.
* I01-F11: `advance_idle()` и плотный активный no-input путь используют разные динамические приближения. Изменять τ без same-state impulse-response сравнения не следует.
* I01-F12: MoE пока создаёт колонки с общей ссылкой `USNeuronCfg`; zonal τ-gradient не подключён. Не вводились новые τ и не менялась идентичность общей конфигурации без доказанного требования к независимости.
* N15: сохранение селективности под homeostasis не доказывается удержанием общей доли firing; отдельный same-input selectivity probe остаётся открытым.

### Проверки

`py_compile` прошёл по шести изменённым модулям и новому тесту. Два запуска через `tools/limited_run.py`: (1) `test_v2_neuron_dendritic_audit.py`, `test_v22_learning_sdr_dendrite.py`, `test_v20_cortical_clock.py` — **79 passed за 6.32 с**, пик **1.60 ГБ**, cap **1.79 ГБ**; (2) новый тест плюс beam-state, v19 runtime и column regressions — **43 passed за 6.10 с**, пик **1.61 ГБ**, cap **3.41 ГБ**. Первый интеграционный запуск обнаружил два устаревших fake-output без нового `zone_prediction_error` и ограничения права записи pytest в `%TEMP%`; фикстуры обновлены, повтор проведён с writable `--basetemp` и прошёл. Обучение и генерация не запускались: исправления контрактов не доказывают прирост полезности ответов.

Ни обучение, ни generation/checkpoint acceptance не запускались. Исправления подтверждены адресными runtime/unit-контрактами; полезность ответа и фактический прирост качества ими не доказаны.

## 113. Итерация I02 — синаптическая передача (04.12.2026)

Аудит `Ziwago v20 — итерация 02. Синаптическая передача` сверялся с текущим рабочим деревом, а не принимался как описание его состояния. Ниже зафиксированы подтверждённые разрывы и решения по каждому классу замечаний.

### Исправленные причинные связи

| Finding | Фактическое состояние после правки | Регрессия |
|---|---|---|
| I02-F02 — все закрытые PDSR-блоки повторно открывались | Удалён fallback `post_open.fill_(True)`. Если все постсинаптические блоки закрыты, `drive_pdsr()` возвращает нулевую проводимость. `last_pdsr_open_rows` и `last_pdsr_all_closed_samples` показывают, что гейт закрыл передачу. | Монотонная последовательность: все блоки открыты → часть закрыта → все закрыты. |
| I02-F03 — объединённая batch-маска давала одному примеру открыть строки другому | Подсказка `apical_subspace_hint` сохраняет форму `[B,N]`; общая маска применяется только для выбора строк GEMM, затем каждый результат маскируется собственной постмаской. До обоих путей используется один существовавший порог события `SPARSE_INPUT_THRESHOLD=1e-6`: амплитуды `|x|≤1e-6` обнуляются одинаково, поэтому соседний элемент batch их не активирует. | Batched forward сравнивается с двумя независимыми forward, включая под-пороговый сигнал. |
| I02-F07 — apical REC-credit использовал `s_t` как pre и post | Колонка сохраняет фактический recurrent pre-вход `_last_x_rec` до замены `_last_s` текущим выходом. Апикальный `w_rec.learn()` получает сохранённый pre и текущий post. Поле и availability bit входят в runtime snapshot; reset и idle сбрасывают доступность перехода. | Проверка различия предыдущего и текущего паттернов и перехват аргументов apical REC-learning. |
| I02-F08/F09 — legacy STP зависел от post-spike и смешивал средние batch-активности | Legacy `learn()` расходует ресурс по пресинаптическому событию, как и внешний clock: постсинаптический спайк не требуется. Расход использует средний pre-вектор, а не `E[pre]×E[post]`. `advance_time()` остаётся единственным владельцем расхода там, где задан внешний/колоночный clock; явный `spend_resource` сохраняет обратную совместимость прямых вызовов. | Разновременные pre/post в разных элементах batch; один вызов на одном физическом событии. |
| I02-F10 — SOC-регулятор опускал `u_syn` ниже общего минимума | Депрессия в `HomeostaticController` применяет уже существующие границы `[0.05,1.0]`, совпадающие с синаптическим расходом и восстановлением. | Начальное `u_syn<0.05`, высокая σ и проверка границ после регуляции. |
| I02-F11 — локальный гомосинаптический credit игнорировал PDSR-гейт | `drive(..., return_transmission_gate=True)` возвращает per-sample pre/post gate. Колонка передаёт этот gate обычному и апикальному `learn()`. Он маскирует текущие coincidence/tag и добавление нового eligibility для закрытых линий. Ранее накопленная eligibility может быть выражена DA позже — это отложенное кредитование прошлого открытого события. Независимая гетеросинаптическая пластичность также остаётся отдельным механизмом. Gate сохраняется в snapshot для соответствия ветви. | Контроль закрытой постстроки и проверка, что production `Column.step()` передал маску из forward в learning. |
| I02-F13 — read-only HetSyn копил фиктивный ISI | При `adapt_tau=False` реальные спайки всё ещё сбрасывают `pre_silence_ticks`, но не меняют `pre_isi_ema` или `tau_syn_het`. | Спайк между read-only интервалами с неизменностью адаптационных параметров. |
| I02-F15 — закрытое обучение в legacy колонке не двигало часы | В standalone `Column.step(learn=False)` теперь вызывается общий synaptic clock с выключенными долговременным decay и plasticity-owned aging; `learn(f_mod=0)` также продвигает event/time state ровно один раз. Несовпадающий `dt` отклоняется, поскольку `USNeuronPool.step()` интегрирует собственный `cfg.dt`; elapsed gaps обслуживает `advance_idle()`. | Закрытый legacy tick и `f_mod=0`; явный отказ при несовпадающем `dt`. |
| I02-F16 — reset сохранял старое рекуррентное событие | `reset_state()` пересоздаёт last-event tensors под новый batch, очищает короткие `z_pre/z_post`, HetSyn trace и latch перехода, сохраняет веса и по умолчанию ресурс `u_syn`. После очистки астроцита `stp_gain` устанавливается из его новой baseline-химии. `reset_synaptic_physiology=True` дополнительно возвращает `u_syn` к базовому ресурсу. Apical injection не выполняется, пока нет нового перехода. | Reset после ненулевого recurrent state; изменение batch; мягкий и полный reset. |
| I02-F17/F18 — численный вход и производные кэши | `drive()` отвергает неверную форму, пустой batch, не-floating и NaN/Inf входы. Кэш effective-weight учитывает shape/device/dtype; кэш HetSyn decay проверяет совпадение устройства/типа с trace и перестраивает буфер после замены типа. | Неверные формы и значения; смена dtype при неизменной форме. |

I02-F06 уже был закрыт в рабочем внешне тактируемом контуре до этой итерации: `advance_time()` один раз расходует `u_syn`, а повторные teaching-вызовы не повторяют расход. Это подтверждено существующим тестом с двумя `learn()` после одного clock tick; код расхода в этом пути не дублировался.

### Сохранённые ограничения и открытые решения

* I02-F01: PDSR остаётся частью вычислительной семантики — апикально закрытая строка не получает синаптическую проводимость. Dense-forward не является oracle-эквивалентом этому механизму; архитектурный эффект следует оценивать как predictive gating. Порог `-0.25` сохранён без перенастройки.
* I02-F04: `sparseprop_heap` переименован в комментариях по смыслу: это диагностическая сортировка по модулю входа, не предсказание ISI и не scheduler `Neuron.step()`.
* I02-F05: `last_flop_efficiency` и счётчики операций не заменены профилем. Они не подтверждают wall-time ускорение; реальное сравнение dense/indexed/PDSR по времени, allocation и GEMM всё ещё нужно.
* I02-F12: HetSyn τ пока влияет на trace, но не введён в conductance/forward. Не выбрана новая рецепторная кинетика или формула преобразования `het_trace` в ток без измеримого контракта.
* I02-F14: различие `p_release` между basal/apical путями требует рецепторного контракта; единый коэффициент не навязывался.
* Гетеросинаптическая пластичность может изменять соседние линии, не открытые PDSR в текущем forward. Эти изменения отделены от закрытого direct homosynaptic credit; их причинность требует отдельного теста, а не подавления всей гетеросинаптической динамики.

### Проверки

`py_compile` прошёл по изменённым модулям и регрессионным тестам. Адресный запуск через `tools/limited_run.py`: **101 passed за 6.47 с**, peak **1.61 ГБ**, Job Object cap **3.39 ГБ**. Проверялись новая suite `test_v2_synaptic_transmission_audit.py`, cortical clock, column regressions, synapse contracts, homeostasis review и beam-state isolation. В отчёте запуска отключён pytest cache provider, чтобы не создавать файлы в конкурирующем `.pytest_cache`.

Обучение, checkpoint acceptance, генерация и full pytest не запускались. Тесты подтверждают причинные контракты synapse/column; они не устанавливают улучшение полезной генерации или реальную аппаратную эффективность PDSR.

## 114. Итерация I03 — локальная пластичность и распределение кредита (04.12.2026)

Аудит I03 сверялся с текущим кодом после I02. Из 22 findings исправлены четыре нарушения причинной передачи/измерения, для которых код задаёт однозначный контракт. Коэффициенты локального правила и временная принадлежность кредитования не перекалибровывались.

### Исправленные контракты

| Finding | Фактическое состояние после правки | Регрессия |
|---|---|---|
| I03-F01 — интегрированная химия превращала `f_mod` в бинарный gate | `IntegratedOrganism.tick()` уже кладёт действующее значение `bundle["f_mod"]` в `organism_context`. `SparselyGatedCorticalMoE.step()` теперь читает его и передаёт `f_mod × routing_weight` в колонки и межколоночное локальное обучение. Старые внешние контексты без `f_mod` сохраняют fallback API-аргумента. Значение проверяется на конечность и неотрицательность. | Внешний clock с `f_mod=0.17`: перехваченные аргументы обоих активных колонок и двух реально используемых межколоночных связей совпадают с `0.17 × routing_weight`. |
| I03-F16 — SI учитывал запрошенное изменение, даже если clamp его удалял | Перед накоплением `si_omega` локальные шаги fast/slow преобразуются в реально применимый displacement относительно текущего веса и его существующих границ. Вычисление повторно использует буферы шага, не клонируя матрицы весов. Запись веса и SI теперь используют один и тот же displacement после PNN/HARD/SOFT ограничений и диапазона весов. | Возбуждающий вес на верхних и тормозный на нижних fast/slow границах: веса не двигаются и `si_omega` остаётся нулём. |
| I03-F19 — token teaching повторно менял базальные параметры дендритного дерева | Второй проход после `inject_apical_error()` заменён на `DendriticTree.learn_apical_gate()`, который меняет только `w_apical_gate`; `alpha` и `w_syn` остаются владельцами локального сомато-апикального обучения внутри колонки. | Проверка реального дерева на ненулевом апикальном событии и контроль вызова выделенного receiver в языковом контуре. |
| I03-F20 — task modulation не доходил до Mesh | `SpikingLanguageLoop.learn()` передаёт действующий `task_modulation` в `CorticalSynapticMesh.learn()`. Он масштабирует зональные и рекуррентные локальные обновления совместно с уже существующими `learning_rate`, DA и NMDA сигналами; ноль возвращает no-op без записи весов и счётчика обучения. | Парный Mesh: изменение модуляции с 0.25 до 1.0 даёт четырёхкратный масштаб запрошенного обновления обоих путей; ноль не меняет веса/счётчик. Fake receiver подтверждает forwarding из токенного teach. |

### Оставшиеся findings и границы текущего решения

* **Оставлены на калибровку, без изменения уравнений:** I03-F02 (локальный gain одновременно меняет ошибку и скорость), F03–F05 (единицы предсказания спайка, бинарный BCM gain и объединение активностного/химического `theta_m`), F06–F07 и F09 (смысл отрицательного DA и capture eligibility при закрытом весовом gate), F10–F11 (различие физического наблюдения и повторного teaching; знаковый FB в usage statistics), F12/F14 (энергетическая цена NO и fan-in зависимость hetero-LTD), F17 (координата числителя/знаменателя SI), F21 (локальный surrogate credit относительно event mask/нормировок), F22 (асимметрия отсечения межколоночного LTD). Здесь нужны раздельные измерения фактического Δw и утверждение желаемой семантики до выбора новых порогов или коэффициентов.
* **Оставлены как архитектурные контракты следующей итерации:** F08 — межобразцовый перенос общего `z_pre` при batch>1 требует определения идентичности/времени жизни строк batch; F13 — NO-полю необходимо явно связать с пре- или постсинаптическими координатами (одной размерности недостаточно); F15 — `branch_kernel` требует анатомического отображения входов на ветви; F18 — языковой dwell-credit колонок требует хранения per-tick teaching state или явно названного приближения вместо позднего чтения последнего состояния; I03-F23/F24 — нужны отдельное происхождение reward и end-to-end oracle. Масштаб этих изменений шире локального фикса и потребует собственных причинных тестов.
* I03-F04/F05 не объявлены исправленными подключением `set_metaplastic()`: порог имеет двух владельцев и изменение без проверки знака/амплитуды пластичности подменило бы неизвестный контракт новым.
* По I03-F22 не менялся `forgetting_noise_floor=1e-4`: аналитический вывод о подавлении малых LTD подтверждается формулой, но выбирать новый floor без измерения шума и замеров доли отсечённых обновлений нельзя.

### Проверки и ограничения

`py_compile` прошёл по изменённым модулям и тестам. Адресный запуск через `tools/limited_run.py`: **62 passed за 5.32 с**, peak **1.59 ГБ**, Job Object cap **6.69 ГБ**. Проверялись локальный SI при насыщенных весах, непрерывный `f_mod` на колонках и межколоночном обучении, apical-only teaching, task modulation через языковой decoder в Mesh, а также ранее существовавшие тесты cortical clock и Mesh vector contract. Лог: `logs/i03_local_plasticity_focused_retry_20261204.log`.

Обучение, генерация, checkpoint acceptance и full pytest не запускались. Четыре исправления подтверждены локальными контрактами, но не доказывают роста полезности генерации, улучшения удержанного качества или стабильности длительной пластичности. Остальные findings I03 требуют калибровки и проверки временного владения кредитом до изменения модели обучения.

## 115. Итерация I04 — долговременная синаптическая память и структурная пластичность (04.12.2026)

I04 проверялась по живой рабочей копии после I03 и выявила разрывы между защитой контакта, фактическим переносом fast→slow и жизненным циклом разреженных Mesh-связей. Исправлен минимальный согласованный срез без изменения порогов PNN, коэффициентов консолидации или правил химической модуляции.

### Исправленные контракты

| Finding | Фактический путь после правки | Регрессия |
|---|---|---|
| I04-F05 — тихий legacy decay обходил scaffold | `GenesisSynapse.learn()` при `enable_scaffold=True` применяет passive decay только к изменяемым `PLASTIC` контактам. `SOFT`, `HARD` и pinned контакты сохраняют оба резервуара. Режим без scaffold сохраняет прежний legacy decay. | `test_silent_legacy_decay_obeys_scaffold_and_pin_masks` сравнивает fast/slow на PLASTIC, SOFT, HARD и pinned адресах. |
| I04-F06/F19 — квалифицированный и эпизодический capture обходили PNN/read-only | `replay_qualification.plan_capture()` использует общий `_mutable_weight_mask()` и запрещает preview/write при `learning_enabled=False`. `EpisodeLedger.capture()` проверяет разрешение и при планировании, и непосредственно перед записью; временно защищённые claims остаются в ledger. | Контракты HARD, read-only и неизменности памяти/claims в `test_v20_long_term_memory_audit.py`. |
| I04-F08 — SWS приписывал replay без cue и без переноса | `GenesisSynapse.consolidate(replay_x=None)` всё ещё может выполнить тегированный SWS-перенос, но больше не повышает `replay_captures` или replay-компонент `pnn_maturity`. При заданном cue replay засчитывается только на адресах с ненулевым фактически применённым переносом. Неверный размер/ранг/нечисловой cue теперь отклоняется до записи. | Сравнение SWS без replay cue и с cue, включая проверку ошибочного cue без побочных эффектов. |
| I04-F09 — тег стирался при нулевом/частичном принятии slow-резервуаром | Native tagged capture и opt-in qualified capture меняют тег пропорционально доле запрошенного переноса, которая реально вошла в slow. Нулевой перенос сохраняет тег и fast-вес; полный перенос гасит тег. Допуск в пределах 4 ULP float компенсирует округление представленного веса. Фактические replay captures увеличивают scaffold-счётчик только при ненулевом переносе. | Saturation, частичное принятие и полный перенос покрыты отдельно; прежний тест с насыщенными SOFT-адресами обновлён на новую семантику. |
| I04-F11 — ChABC маска имела опасный fallback и завышала число открытых связей | `trigger_chabc_event()` валидирует размерность `post_mask` и неотрицательную длительность до изменения состояния; неверный вход вызывает `ValueError`, а pinned HARD контакты остаются HARD и не входят в `n_unlocked`. | Проверка invalid mask/duration без побочных эффектов и pinned адреса в ChABC. |
| I04-F13 (часть) — `max_frac=0` всё равно давал один topology change | Бюджет structural plasticity больше не округляет ноль вверх: `max_frac=0` запрещает и pruning, и sprouting. Знаменатель по всем адресам и row-major выбор среди weak-кандидатов не менялись. | При наличии слабого ребра и свободного адреса `max_frac=0` оставляет topology неизменной. |
| I04-F16/F17 — обычное Mesh-обучение воскрешало удалённые адреса, REM-слот наследовал прежний eligibility | `CorticalSynapticMesh.integrate()` не накапливает eligibility в пустых слотах; `learn()` маскирует дельты по текущим активным рёбрам, а пустая строка остаётся нулевой. SWS очищает след удалённого ребра. REM сбрасывает eligibility при повторном занятии слота и определяет дубликат только среди активных адресов. | Prune→stale-credit→learn и повторное занятие слота проверены для зонального и рекуррентного пути. |
| I04-F18 — REM смешивал координаты локального источника и Mesh-цели | REM сначала проецирует свежие zonal traces в mesh-популяцию (`fresh_mesh`), затем выбирает глобальные target индексы для локального source. Recurrent sprouting использует ту же агрегированную проекцию. | Настроенная таблица `zone_targets` доказывает создание адреса в mesh-координате и сброс trace выбранного слота. |
| I04-F21 (часть) — `transferred_synapses` считал запрос, а не эффект | `consolidate()` теперь сообщает количество ненулевых `applied_transfer` после saturation, SOFT cap и защиты, сохраняя отдельно `requested_transfer_l1` и `applied_transfer_l1`. | SOFT-связи у верхней границы имеют ненулевой запрос, нулевой перенос и нулевой transfer count. |

### Оставшиеся findings и границы

* Не менялись I04-F01–F04 и F07: происхождение начального HARD scaffold, полный эффективный SOFT предел, decay fast traces и общий предел SOFT требуют измерений обучаемости/сохранения, а не нового численного правила.
* Не менялся I04-F10: совпадение cue показывает совпадение активных входов, но само по себе не доказывает episode provenance. Нужен контракт с идентификатором события и владельцем trace; текущий capture не объявляется доказательством такого происхождения.
* I04-F11 закрыт только по API-маске и учёту pinned связей. Семантика окончания окна ChABC и автоматический production-вызов не добавлены: проект пока не определяет, какой наблюдаемый сигнал открывает/закрывает лабильность и какие поля защиты должны меняться при expiry.
* I04-F12/F14 остаются открыты: общая политика удаления native eligibility и обновление homeostatic row setpoint после morphogenesis требуют отдельной цели retention. В I04-F13 исправлен только нулевой бюджет; знаменатель бюджета и row-major порядок выбора остаются без измерительного основания.
* I04-F15 остаётся на следующую работу по сну: активный production SWS всё ещё использует прежние параметры вызова; новые коэффициенты химии/веретён здесь не вводились без подтверждённого источника и единиц.
* I04-F20 остаётся архитектурным выбором: `EpisodeLedger` защищён от записи в HARD/read-only, но он не стал штатным владельцем native replay. Продакшн-встраивание LocalCredit/ledger требует явного решения о происхождении и времени жизни episodic shares.
* I04-F21: исправлен только transfer count. `estimated_half_life_ticks` остаётся эвристикой, KL сравнивает веса на текущем структурном носителе, а не исходную топологию. I04-F22 — термин `slow_reservoir_pct` для readout shield всё ещё требует уточнения; эта трасса не является физическим переносом веса.

### Проверки и ограничения

`py_compile` прошёл по изменённым модулям и новым регрессиям. Финальный адресный запуск через `tools/limited_run.py`: **136 passed за 6.63 с**, peak **1.60 ГБ**, Job Object cap **6.00 ГБ**. Лог: `logs/i04_long_term_memory_acceptance_20261204.log`. Он включает новые проверки I04 и существующие тесты tagged/replay capture, EpisodeLedger, local credit, cortical sleep, Mesh telemetry/vector contracts, transactional credit, synapse contracts, cortical clock и актуализированный time-based fixture homeostasis.

Соседняя проверка сначала выявила два устаревших fixture: при `wnorm_every=1` тест задавал `regulation_reference_dt_ms=32` мс и вызывал `regulate()` с `dt_ms=1`, ожидая немедленный scaling. Fixture теперь явно задаёт физический интервал 1 мс; код `HomeostaticController` и его time-based cadence не менялись.

Обучение, checkpoint acceptance, генерация и full pytest не запускались. Результат подтверждает причинные контракты операций памяти и Mesh, но не показывает, что долговременная память улучшает удержанное качество или полезную генерацию на checkpoint.

## 116. Итерация I05 — интернейроны PV/SST/VIP и E/I (04.12.2026)

### Исправленные контракты

| Участок | Изменение | Проверка |
|---|---|---|
| `ziwago/cortex/column.py::CorticalColumn.inject_apical_error` | SST-обучение больше не подставляет искусственную активность `0.01`: апикальная ошибка меняет `w_sst_in` только при реально ненулевом `self.sst`. Остальные апикальные пути обучения работают по прежнему контракту. | Нулевая SST-активность и ненулевая апикальная ошибка оставляют матрицу SST неизменной. |
| `ziwago/cortex/column.py::CorticalColumn.step` | Локальные PV- и SST-обновления теперь масштабируются непрерывным `max(0, f_mod)` и пропускаются при нулевом gain. PV-правило по-прежнему остаётся корреляционным и использует прежний порядок событий; временное iSTDP не заявляется. | Парные controlled-шаги при `f_mod=0.5/1.0` дают линейное отношение локальных Δw; при `f_mod=0` PV-матрица не изменяется и не подвергается побочному floor-clamp. |
| Interneuron cost telemetry в `column.py` | Счётчики PV и SST теперь ведутся отдельно (`measured_pv_*`, `measured_sst_*`) и суммируются в прежние `measured_interneuron_*` перед передачей в `MinicolumnStateHierarchy`. Считаются фактически изменённые элементы матриц, а не запрошенный шаг. | Контролируемый SST-шаг сверяет каждый счётчик с числом реально изменённых весов и строк. |
| `CorticalColumn.reset_state` | Остальные интернейронные состояния (`pv/sst/vip`, `v_*`, `vip_drive`) уже сбрасывались. Теперь к ним добавлен нейтральный `_last_sst_gate=1.0`, чтобы апикальный teaching до первого нового шага не наследовал старую дизингибицию. | Высокий старый VIP-гейт затем reset возвращает активность к нулю и SST-гейт к единице. |
| Light beam snapshot в `ziwago/cortex/moe_cortex.py` | В снимок динамического состояния добавлены `last_i_inh_soma` и `last_i_inh_apical`. Это восстанавливает принадлежность диагностических компонент токов выбранной ветви; семантика следующего token score не меняется. | Изменённые после snapshot поля восстанавливаются вместе с `w_pv_in` и `w_sst_in`. |

Комментарий в PV-коде уточнён: реализованная локальная формула — гомеостатическая корреляционная пластичность; наличие у неё временных pre/post следов не подтверждено.

### Проверки и ограничения

Через `tools/limited_run.py` выполнены новые регрессии I05, `tests/test_v22_beam_state_isolation.py`, homeostasis, pathology, local-plasticity, column logic и обновлённый SST-teaching тест: **46 passed за 5.84 с**, пик памяти **1.64 ГБ**, Job Object cap **4.25 ГБ**. Лог: `logs/i05_interneuron_adjacent_acceptance_final_20261204.log`. Первый запуск упёрся в отказ Windows при создании стандартного `pytest` temp-каталога; повтор с отдельным `--basetemp` прошёл.

Отдельный более широкий адресный прогон этих модулей вместе со всем `tests/test_v19_spiking_language.py` дал **72 passed, 27 subtests passed, 4 failed** за 19.31 с, пик **1.67 ГБ**, лимит **5.00 ГБ**. Оставшиеся отказы принадлежат старым контрактам language/generation: два теста генерируют при пустом decoder vocabulary; один ожидает, что spike/L5-признаки обязательно сдвинут token scores; один передаёт `auxiliary_logits` в API `SpikingLanguageLoop.learn`, который сейчас такого параметра не принимает. Эти четыре проверки не изменялись под видом успеха I05 и требуют отдельного решения по актуальности/исправлению. Полный pytest, обучение, checkpoint evaluation и генерация не запускались.

### Оставшиеся findings

Не менялись PV-forward и выбор k-WTA: `v_pv` всё ещё не является источником выходной проводимости, а маска освобождения всё ещё строится по предыдущему PYR-паттерну. Нужны impulse-response и stimulus-switch измерения прежде чем менять задержку, амплитуду и устойчивость обратной связи. Насыщение PV-проекции и причинная принадлежность текущего PV-веса к фактически доставленной проводимости также не проверялись; текущая пластичность всё ещё не является временным iSTDP.

Не выбраны без измерений: совместное VIP-действие на SST и NMDA, связанная `w_sst_in` матрица двух направлений, индексная адресация VIP, независимые VIP/SST batch-состояния и согласование local PV-learning с SOC. Остались диагностические вопросы I05-F12–F18: знак/временная семантика GABA-токов, полнота E/I-метрик, популяционное распределение, elapsed-time для патологии, реальные владельцы ALLO/residual-сигналов и эффект опиоидов после clamp. `advance_idle` остаётся аналитическим приближением active VIP/SST динамики. Проверка 19 тестов не закрывает предложенный в I05 acceptance-набор из 26 пунктов и не доказывает улучшение firing или полезной генерации.

## 117. Итерация I06 — астроциты, LFP и внеклеточные поля (04.12.2026)

### Исправленные и подтверждённые контракты

| Участок | Текущее состояние | Проверка |
|---|---|---|
| `CorticalColumn.reset_state` и `advance_idle` | I06-F08 и F07 уже были закрыты в рабочем дереве: reset синхронизирует Ca=0, нейтральный astrocytic STP-gain и базовый dendritic threshold; cold decay пересчитывает STP и `theta_ca` до следующего active forward. Новые регрессии закрепляют эти инварианты. | Ca=0.5 → reset даёт `stp_gain=1` и baseline `theta_ca`; после 5000 мс idle gain и порог соответствуют уже затухшему Ca. |
| Restore migration в `ziwago/organism/flat.py` | Для FF/FB/REC добавлена сверка `stp_gain` с `mean(AstrocyteMicrodomain.current_gate())`, построенным из восстановленного Ca. Изменения записываются в `restore_migrations["astrocytic_stp_gain_reconciled"]`; долговременные веса не меняются. | Искусственно несовпадающий legacy gain 1.5 при Ca=0 приводится к 1.0; отчёт перечисляет три синапса, `weights_changed=false`. |
| `EphapticLFP` API в `ziwago/cortex/lfp.py` | Active step проверяет конечный неотрицательный `dt`, `[B,N]`, согласованные shape/device/dtype, floating-point тип, конечность токов/текущих layer-state и целостность history до записи. Производные значения вычисляются до commit; `dt=0` — no-op. Slice ranges и параметры конструктора проверяются. `reset_state` принимает device/dtype, а `CorticalColumn.reset_state` передаёт устройство и dtype сомы. | Неверные dt, NaN, shape и dtype не меняют LFP/history; нулевой dt не добавляет наблюдение; reset сохраняет заданные batch/dtype. |
| Документация модели | Уточнено, что поле ограничено ±1.5 мВ как входной proxy, а не гарантированный сдвиг V_s. В `neuron.py` оно входит как `ephaptic_mv * g_l`; мембранный делитель проводимостей уменьшает/изменяет фактический ответ, и поле используется на следующем тике. Комментарий астроцитарного порога исправлен: при Ca=2 формула `-4 * mean(Ca)` даёт −8 мВ. | Сверено с `EphapticLFP.step`, `CorticalColumn.step`, `USNeuronPool.step` и `AstrocyteMicrodomain.theta_ca_shift`. |

### Проверки и ограничения

Через `tools/limited_run.py` прогнаны новые I06-регрессии вместе с I05, существующими astrocyte/restore/clock/beam/dendrite проверками: **115 passed, 6 subtests passed за 11.13 с**, пик памяти **1.61 ГБ**, Job Object cap **4.24 ГБ**. Лог: `logs/i06_glia_lfp_final_20261204.log`. Full pytest, обучение, checkpoint evaluation и генерация не запускались.

### Оставшиеся findings

Не менялись I06-F01–F06: общий средний глиальный gain и theta-порог сохраняют пространственную свёртку; рабочие диапазоны насыщения требуют измерения на реальном входном распределении. Forward использует гейт, существовавший до текущего спайка, а локальное обучение получает постсобытийный гейт; это различие оставлено как отдельная временная семантика до same-tick trace, а не объявлено исправленным. Астроцитарный источник остаётся соматическим spike pattern.

Не менялись batch-контракты: AstrocyteMicrodomain при смене batch формы может переинициализировать Ca, а EphapticLFP сводит batch к общему полю; полная независимость требует отдельного дизайна состояния и snapshots. История LFP при cold jump содержит observation samples без timestamps и не является равномерной временной сеткой. Lag-PLV в этой линии питается rate-driven фазой, не измеренной ламинарной LFP-фазой.

Не менялись ACL I06-F21–F23 и сопряжённая химия: штатный диапазон `d_nmda→C→gain` требует причинного замера на том же токене до изменения параметров; HARD пока не доказывает физического блокирования строк, `retention_ok` использует default, а ACL-часы не привязаны к общим часам организма. Также не добавлялись glutamine→`u_syn` recovery, локальный astrocytic Ca→D-serine receptor wiring или отдельный энергетический тариф для поля: для них нужно определить владельца сигнала и измеримую цель. Acceptance-план I06 из 27 пунктов не запускался целиком; проведённые регрессии не подтверждают сенсорную селективность или улучшение полезной генерации.

## 118. Итерация I07 — нейронная энергетика, ATP и метаболический гомеостаз (04.12.2026)

### Исправленные причинные связи

| Участок | Изменение | Проверяемый контракт |
|---|---|---|
| `ziwago/organism/integrated.py::_observe_cortical_load` → `OrganismPhysiology.advance` | CA собирается в отдельный вектор по активным зонам; dormant-зоны получают нулевой свежий Ca-вклад. `previous_ca` сохраняет старую глобальную семантику для ECB/NO и старых вызывающих сторон. | Для per-zone `C_z`: `L_eff,z = L_z + calcium_load_gain * C_z/(C_z + calcium_half_saturation)`. Без `ca_by_zone` сохраняется legacy-контракт: глобальный `ca_mean` транслируется на все зоны. |
| `OrganismPhysiology.last_inputs` и `IntegratedOrganism.last_tick` | Разделены эффективная нагрузка, применённая базовая нагрузка, локальная Ca-цена и новая нагрузка, наблюдённая после cortical forward. Добавлены source/apply/observe tick IDs. Новая `previous_load` хранится в float64, чтобы телеметрия совпадала со значением следующего интеграционного интервала. | На tick 1 применяется начальная нагрузка с source tick 0; после cortical forward нагрузка отмечается как наблюдённая на tick 1 и применяется на tick 2. |
| `ziwago/organism/flat.py::apply_restore_migrations` | Добавлена явная миграция pending per-zone Ca и provenance tick. Legacy scalar Ca разворачивается в вектор для одного следующего шага; неизвестный source tick помечается текущим tick восстановленной химии. | В `restore_migrations["integrated_metabolic_observation"]` виден источник каждого восстановленного поля; ошибочная shape/неfinite CA не маскируются. |
| `IntegratedOrganism.tick` → `SparselyGatedCorticalMoE.step` | Добавлены `zone_f_mod` и `zone_learning_enabled`. Зональный gain строится из уже существующего `f_mod` с отношением `ATP_z / mean(ATP)`; ниже уже заданного `theta_energy` он равен нулю. Локальная колонка обучается только при открытом глобальном режиме и локальном ATP выше этого порога. Межзональный connector требует допуска обеих его зон и получает меньший из двух локальных gain. | При одинаковом входе и среднем ATP выше порога истощённая зона не входит в локальное обучение, а обеспеченная зона остаётся допущенной; новые численные коэффициенты не вводились. |
| `USNeuronPool.project_idle_state`, `advance_idle`, `CorticalColumn.advance_idle` | Добавлена read-only проекция `V_s` и Ca для наблюдателей dormant-состояния. Idle CA теперь принимает существующий `scco_ca_scale`; active и idle decay используют один постоянный коэффициент очистки. | Проекция не меняет исходный нейрон; применение `advance_idle` с тем же dt/scale совпадает с проекцией по CA. |
| `IntegratedOrganism._update_interoception` | Для dormant-зон интероцепция использует проекцию на общий cortical tick, не оставляя вектора Ca и соматический потенциал устаревшими. В `last_tick` пишется возраст каждого интероцептивного наблюдения. | Разница 5−2 тика даёт возраст 3 мс; проекция не преждевременно мутирует колонку. |
| `HomeostaticController.regulate` и `IntegratedOrganism.tick` | Устранена конкуренция двух писателей `met_gain`: когда интероцепция включена, она владеет этим актуатором; SOC сохраняет остальные регулировки и может менять `met_gain`, когда интероцепция выключена. | `allow_met_gain_updates` — явный флаг и поле отчёта. Параметры весового scaling отделены и прежний API сохраняет `True` по умолчанию. |

### Проверки и фактические границы

Через `tools/limited_run.py` выполнены адресные I07-регрессии вместе с тестами кальциевой политики, метаболизма, интероцепции, cortical clock, beam-state isolation и chemistry restore: **112 passed, 6 subtests passed за 13.24 с**, пик памяти **1.65 ГБ**, Job Object cap **3.16 ГБ**. Лог: `logs/i07_metabolic_final_20261204.log`.

Первый запуск выявил, что старый тест Process S полагался на не состаренные dormant-состояния и прежнее случайное пересечение allostatic threshold. Тест теперь подаёт фиксированный allostatic drive и проверяет именно причинный актуатор. Это изменение тестового сигнала, не порога физиологии. Также измеренная нагрузка переведена в float64, чтобы устранить округление, из-за которого прежняя проверка `places=6` расходилась на 5.7e-7.

Отдельный более широкий compatibility запуск вместе с `test_v20_physiology.py`, `test_v20_integration.py` и `test_language_wiring_credit.py` дал **96 passed, 8 failed**. Два отказа находятся в старых physiology-тестах: один ожидает, что отрицательный RPE не меняет HT, хотя действующий контракт `reward()` явно повышает 5HT; второй содержит обращение к неопределённой переменной `report`. Шесть integration-тестов расходятся с текущим API/fixtures: один mock не даёт `zone_spikes`, `_inference_cortical_step` и `_chemistry_policy_features` отсутствуют, untrained decoder корректно отклоняет пустой словарь, а ожидания про fast-path invalidation и ключ `full_dwell` не совпадают с текущей реализацией. Эти отказы требуют отдельного тестового/API аудита; они не скрыты и не включены в I07-pass число.

### Что остаётся открытым

* F05 закрыт только для обучения самой зоны и межзональных `BlockSparse32x32Connector` рёбер. Глобальные mesh/readout и прочие cross-zone обучающие пути всё ещё получают общий допуск; для их локального бюджетирования нужен явный владелец принадлежности обновления.
* F12 закрыт для idle-интервала с постоянным `scco_ca_scale`. История смен фаз/scale внутри длинного dormant-разрыва не воспроизводится. Дополнительная idle-очистка CA пока не записывает отдельную цену ATP.
* F02 теперь маркирует source tick и текущий applied interval, но не переносит фазу, в которой нагрузка была измерена. Поэтому F20 остаётся: запрос сна может применить предыдущую wake-нагрузку уже в NREM; поведение стало наблюдаемым, но семантика перехода отдельно не выбрана.
* Не изменялись F03–F04 и F06–F11: формула энергетической цены и её неполный scope, индивидуальная готовность зон к пробуждению, адаптация порога, различающаяся чувствительность FF/FB/REC/Mesh, down-phase recovery и wake cue требуют отдельных контрактов и same-state измерений.
* Не изменялись F13–F15 и F18–F19: совместное действие Ca-очистки на торможение и энергетический сигнал, достижимость сна при устойчивой нагрузке, replay admission, дополнительный Process S и эвристическая стоимость dwell. Коэффициенты `sleep_recovery_multiplier`, `atp_burn_per_ms` и `calcium_load_gain` не перенастраивались.

Полный pytest, обучение, checkpoint evaluation, generation и длительный sweep не запускались. Исправления закрывают причинную локализацию, temporality и явное владение несколькими метаболическими актуаторами; они не доказывают улучшение полезной генерации или соответствие реального энергопотребления организма.

## 119. Итерация I08 — глобальная нейрохимия и нейромодуляция (04.12.2026)

### Исправленные причинные связи

| Участок | Изменение | Проверяемый контракт |
|---|---|---|
| `IntegratedOrganism._adaptive_dwell_budget` | Планировщик читает текущие `chemistry.bundle()["da"]` и `da_phasic`, а не `last_tick` с прошлым эффективным DA-агрегатом. | Reward между cortical ticks сразу виден dwell-плану; устаревшие limbic/hippocampal добавки не маскируют новый reward trace. В telemetry указаны источники обоих значений. |
| Chemistry OFF → кортикальные локальные поля | Перед MoE forward очищаются `column._no_ltp_field` и `column._vol_eject`. Сам `VolumeTransmission` при этом не пересоздаётся и остаётся замороженным, пока его actuation выключена. | ON-поля, оставшиеся на тех же колонках, отсутствуют в первом OFF forward и не могут повторно менять `u_syn` или обучение. При повторном включении новые поля поступают по обычному post-forward обновлению. |
| ExtendedChemistry CRH/E2 → `CorticalColumn` → BCM | Существующий `theta_ltp_shift()` добавлен в `_mod_ctx`; `CorticalColumn.step` и `_advance_synaptic_clock` включают его в действующий порог: `theta_m0 + _bcm_post_activity + theta_ltp_shift`. При OFF shift равен нулю. | Проверяется фактический `theta_m` активной колонки и восстановление baseline-компонента после отключения actuation. Формула эффектора уже существовала: `0.5*CRH - 0.3*E2`; новые коэффициенты не вводились. |
| ExtendedChemistry ATP_ext → SWS cortical pruning | На NREM→REM переходе считывается `microglial_prune_boost()` и передаётся через `SparselyGatedCorticalMoE.consolidate_sws` в существующий `CorticalColumn.consolidate`/`GenesisSynapse.structural_plasticity`. При chemistry OFF передаётся нейтральное `1.0`. В sleep report пишутся ATP_ext, gain и source tick. | Регрессия проходит через `_on_sleep_phase`; отдельно проверяется передача gain от MoE к колонкам. Существующий диапазон ограничения gain структурного пластического актуатора остаётся прежним. |
| Диапазоны физиологической конфигурации и restore | `PhysiologyConfig` отвергает значения, которые способны породить выход за существующие диапазоны потребителей: tonic DA, NE baseline/максимум, максимум ACh, HT, cortisol и ECB. `OrganismPhysiology.normalize_restored_state` нормализует signed `da_phasic` в пределах `phasic_limit` с видимым отчётом и повторно валидирует конфигурацию. | Невалидная конфигурация обнаруживается до первого химического/коркового тика; неfinite или слишком большой restored DA trace не проходит в runtime без записи в `restore_migrations`. |
| Регрессии базовой физиологии | Проверка signed reward теперь учитывает существующий отрицательный RPE→5HT импульс. Проверка detached telemetry возвращена в свой тест, где доступны `report` и `theta`, вместо ошибочного обращения к этим локальным переменным в соседнем тесте. | Проверяются действующий reward-контракт и независимость телеметрического снимка от runtime-состояния. Поведение физиологии не изменено ради устаревшего ожидания. |

### Проверки и фактические границы

Через `tools/limited_run.py` выполнены `tests/test_v20_chemistry_i08_regressions.py`, `test_v20_physiology.py`, `test_volume_chemistry.py`, `test_v20_cortical_sleep_plasticity.py` и `test_v22_restore_chemistry_migration.py`: **109 passed, 6 subtests passed за 8.49 с**, пик памяти **1.58 ГБ**, Job Object cap **2.22 ГБ**. Лог: `logs/i08_global_chemistry_final_20261204.log`. `py_compile` для изменённых runtime-файлов и I08-теста прошёл. В pytest остаётся безвредное предупреждение Windows cache `WinError 183`; набор завершился с кодом 0.

Первый полный повтор после добавления проверки legacy-снимка дал **1 failed, 108 passed**: тест обнаружил, что `hasattr()` видит class-level default `da_phasic` у dataclass даже при отсутствии поля в распакованном экземпляре. Миграция теперь проверяет `vars(self.s)` и записывает явный `legacy_state_default`; отдельная проверка миграции и последующий полный адресный набор прошли.

Отдельный acceptance на изменённый вопрос 5HT и detached telemetry тоже включён в эти 109 проходов: оба прежних тестовых разрыва исправлены в тестах без изменения runtime-семантики. Полный pytest не запускался.

### Что остаётся открытым

* I08-F06 остаётся частично подтверждённым: отложенный column token teaching может применить последний `_mod_ctx` к eligibility, агрегированной за несколько тиков. Фиксация активных экспертов в стандартном dwell сужает сценарий, но per-event chemistry/eligibility ledger не добавлен: он потребует timestamp-контракта для накопления, reward и teaching, а также явного snapshot/restore и branch-семантики.
* I08-F23 не исправлялся. Текущий `chemistry_actuation_enabled=False` остаётся сравнением с нейтральными/отключёнными extended-рецепторами, а не matched-baseline сравнением фиксированной химии с динамической химией. Для причинного теста полезности динамики нужен отдельный режим фиксированных reference-концентраций при тех же базовых рецепторных путях.
* I08-F19 закрыт только для двух доступных исполнительных операций CRH/E2 и ATP_ext. BDNF остаётся без исполнительного эффекта: его действующая τ≈7.82 мс слишком короткая, чтобы без отдельного временного контракта подавать её как драйв долгоживущего DG-нейрогенеза или REM-спрутинга. Нужен замер источника и интеграции сигнала, прежде чем выбрать получателя.
* Не менялись I08-F01–F03, F05, F07–F18 и F20–F21: семантика tonic DA, composition D1/D2, provenance dataset-quality reward, бинарный гиппокампальный DA-burst, смешение novelty/stress/threat, границы Network Reset/ACh/5HT/ECB, глобальный NO и гормональные фазы требуют отдельных контрактов и измерений. Adaptive dwell теперь использует только текущий сохранённый физиологический reward trace; лимбические и гиппокампальные временные добавки по-прежнему не хранятся как независимые компоненты.
* Регрессии доказывают причинное изменение dwell-input, BCM threshold и SWS-pruning input, но не улучшение spike activity, полезной генерации, retention или качества обученного checkpoint. Эти поведенческие эффекты и matched chemistry ablation не измерялись.

Обучение, генерация, checkpoint evaluation, полный pytest и длительный sweep не запускались.

## 120. Итерация I09 — локальная нейрохимия и VolumeTransmission (04.12.2026)

### Исправленные контракты

| Участок | Изменение | Проверяемый эффект |
|---|---|---|
| `GenesisSynapse.learn` и `CorticalColumn.step` | NO-LTP больше не выбирает pre/post-ось по совпадению длины с `n_pre`/`n_post`. Поле обязано иметь одномерную форму и явно названную ось; колонка передаёт `post`, соответствующий кальциевой координате источника VolumeTransmission. | Один NO-фокус изменяет одну и ту же постсинаптическую строку на квадратной и прямоугольной матрицах. Осознанная pre-ось доступна только при явном `ltp_field_axis="pre"`. Несовместимая ширина/отсутствующая ось вызывает `ValueError` до локальной пластичности. Это закрывает I09-F01 и случайную, выведенную из формы часть I09-F02. |
| NO-LTP при post-оси | NO-добавка для постсинаптической координаты умножается на текущий pre-trace согласно существующей post-ветке. | При нулевом pre-trace NO-поле само по себе не создаёт коррелированную запись. Явно объявленная pre-ось сохраняет существующее гетеросинаптическое правило; его биологический смысл ещё требует отдельного решения. |
| `VolumeTransmission` публичный вход и конфигурация | Проверяются положительные конечные `no_tau`, `no_d`, `h2s_tau`, положительный `n`, допустимый `radius`, floating dtype/device входов, конечный неотрицательный Ca, `spikes ∈ [0,1]`, конечность/форма и физические диапазоны восстановленных полей, а также диапазон `zone_fields`. Внутренние batch-поля валидируются до commit всей новой формы/device/dtype. | Плохой вход или внутреннее состояние отвергаются без частичного изменения полей. Конкретные пределы не добавляют новых численных параметров модели. Закрыта описанная часть I09-F17. |
| Runtime-переключение `volume_chemistry_enabled` | При выключении не выполняется обновление extended-агентов и локального поля; уже скопированные `_no_ltp_field`/`_vol_eject` очищаются. При создании организма сразу с OFF сохраняется прежний компактный telemetry-контракт. SWS не применяет ATP→microglia актуатор при OFF. | Поля не остаются исполнительными входами колонки после переключения режима. Владельцы xchem/volume, если они уже созданы, остаются в памяти и отражаются как retained state; долговременные веса не трогаются. Закрыта исполнительная часть I09-F19. |

### Регрессии и результат проверки

Добавлен `tests/test_v20_local_chemistry_i09_regressions.py`; старый тест opt-out в `tests/test_volume_chemistry.py` обновлён с требования «атрибут отсутствует» на фактический инвариант «актуатор отсутствует или равен None». Это отражает уже существующую очистку при отключённой химии, а не ослабляет проверку поведения.

Через `tools/limited_run.py` выполнен адресный совместимый набор I09/I08, VolumeTransmission, локальной пластичности, cortical clock/sleep и restore chemistry: **209 passed, 6 subtests passed за 9.32 с**, пик памяти **1.60 ГБ**, Job Object cap **3.03 ГБ**. Лог: `logs/i09_local_chemistry_compat_final_20261204.log`. Осталось одно предупреждение кэша pytest Windows (`WinError 183`); набор завершился с кодом 0. Не выполнялись полный pytest, обучение, генерация или checkpoint evaluation.

Первые целевые запуски выявили устаревшее ожидание теста opt-out (`_no_ltp_field` обязан отсутствовать) и два дефекта fixture: не был задан владелец `xchem`, а напрямую созданная колонка не прошла `reset_state`. Исправлены ожидание на инвариант отсутствующего/`None` актуатора и подготовка тестового состояния; итоговый набор прошёл.

### Что осталось открытым

* I09-F03–F06: накопленное NO не распространяется после источника; индексное ядро не имеет физической геометрии и единиц расстояния; межколоночное соседство зависит от порядка индексов; zero-padding создаёт краевой mass loss. Это требует определения геометрии зон и boundary condition, поэтому коэффициенты и оператор не менялись.
* I09-F07–F08: глобальная max-нормировка связывает удалённые зоны и уничтожает затухание амплитуды NO на входе LTP-гейта. Не подбирался новый receptor scale: нужна measured calibration концентрация→эффект и same-state проверка удалённого очага.
* I09-F09–F14: не менялись ответ 2-AG на одиночный спайк, происхождение Ca-сигнала, химия dormant-зон, достижимость fatigue, направление/охват ejection, pending-event при смене экспертов и зависимость ejection от разбиения времени. Отдельно требуется разделить executor test и естественную достижимость события.
* I09-F15–F16: H₂S всё ещё не имеет живого потребителя; batch-независимость модуля не доказывает независимость production-потребителей, включая NO, ejection и обучение.
* I09-F18: `VolumeTransmission` всё ещё владеет отдельными defaults вместо конфигурации, полученной из единого химического владельца. Перенос значений требует согласования единиц и источника параметров; пока использованные значения не менялись.
* I09-F20: если отключён `chemistry_actuation_enabled`, физическая химия замораживается вместе с VolumeTransmission и не стареет по глобальным часам. Новая логика config-OFF устраняет осиротевшие исполнительные поля, но не задаёт часы такой отдельной ablation-политики и её возобновления.

Исправления закрывают адресацию оси и границы API, но не закрывают предложенный Volume Transmission Acceptance V01–V25 и не доказывают улучшение firing, полезной генерации, хранения знания или физической калибровки NO/2-AG/H₂S.

## 121. Итерация I10 — критичность, SOC и гомеостаз (04.12.2026)

### Исправленные контракты

| Участок | Изменение | Проверяемый эффект |
|---|---|---|
| `IntegrationConfig.criticality_window` → `CriticalityMonitor` | Production-конструктор передаёт настроенное окно глобальному MR; `push_zones()` создаёт окна той же длины. При первом измерительном тике после restore старые global/zonal deques приводятся к конфигурации с сохранением последних отсчётов. | Окно 64 даёт maxlen 64; legacy histories 2000/600 сжимаются до 64 без потери последних значений. Закрывает wiring-часть I10-F04 и состояние старого snapshot. |
| `CriticalityMonitor.push()` / `push_zones()` / `push_local_columns()` | Проверяются тип, конечность и неотрицательность наблюдений до записи. Зональный batch валидируется целиком перед изменением любой очереди. Локальные скаляры проверяются на конечность и диапазон `[0, 3]`, соответствующий диапазону MR-результата. Конструктор проверяет `k_max`, окно, цель и `novel_quantile`. | NaN/Inf/отрицательные отсчёты и невалидная конфигурация не меняют историю, готовность или состояние лавины. Закрыта входная/атомарная часть I10-F26. Семантическое различение local surrogate и MR остаётся открытым ниже. |
| `HomeostasisCfg` и `HomeostaticController.regulate()` | Проверяются цель/tolerance/границы sigma, `mr_kmax` и target firing rate. `sigma=None` разрешён только при `monitor.sigma_hat_ready`; явное измерение ограничено конечным диапазоном `[0, 3]`. Все проверки выполняются до счётчика SOC и актуаторов. | Устаревший scalar `sigma_hat` остаётся доступен как история, но прямой вызов регулятора не применит его при `ready=False`; невалидные значения не изменяют `_tick`, веса, ресурсы, PV или met_gain. |
| `IntegratedOrganism.tick()` → HomeostaticController | SOC передаёт конкретную оценку из свежего `criticality` report, после production-гейта `available=True`, вместо неявного чтения поля монитора. | Контроллер получает то же измерение, которое разрешило вызов; готовность/значение не могут расходиться между report и актуатором. |
| `CriticalityMonitor.dynamic_range()` | Расчёт использует входные интенсивности, соответствующие 10% и 90% измеренного диапазона ответов; входы сортируются вместе с ответами, затем интерполируются. Проверяются размерность, длины, конечность, монотонность, уникальность входов и положительность I10/I90. | Одинаковые выходы при разных входных кривых дают разные динамические диапазоны (9.54 dB и 20 dB в контрольном примере). Закрывает вспомогательный I10-F13; production-потребитель метода по-прежнему не найден. |

### Что осталось открытым

* I10-F01–F03: текущий MR всё ещё может интерпретировать конечновыборочный iid шум, периодичность или внешний тренд как sigma около единицы. Не добавлялся непроверенный порог значимости/R² и не менялась формула: нужен acceptance-набор независимых, периодических, трендовых, внешне драйвируемых и oracle-branching рядов с измерением ложноположительных результатов и мощности.
* I10-F05: readiness теперь отсекает прямое применение устаревшей оценки в SOC. Политика уже накопленного `criticality_gain` при потере оценки остаётся прежней (hold); выбор relax/disable и возраст измерения требуют отдельного контракта, поэтому гейн и его коэффициенты не перенастраивались.
* I10-F06–F08: локальные MR не подключены к production SOC. Sparse routing смешивает смену наблюдаемой популяции с динамикой сети; `local_sigma` остаётся эвристическим surrogate, а `push_local_columns()` пока сохраняет совместимый управляющий путь и не получает provenance-разметку. Зональный SOC не включался до определения exposure/timestamp и разделения surrogate от MR.
* I10-F09–F12, F14–F24: регуляторные коэффициенты, цель SOC, ALIF/IP, метаболизм, PV/iSTDP, cadence/decay, sleep phases, routing/dwell и пороги лавин не менялись. Эти findings требуют парных вмешательств и измерения физического времени, а не только статического анализа.
* I10-F25 и snapshot alias-инвариант: общий timestamp измерения/актуирования и проверка `life.homeostatic.monitor is life._criticality_monitor` после полноценного checkpoint restore остаются отдельными проверками.

### Проверки

Добавлен `tests/test_v20_criticality_i10_regressions.py`; stale-signal acceptance в `tests/test_criticality_control.py` обновлён так, чтобы проверять отказ от повторного SOC при невалидном текущем MR. Адресный набор через `tools/limited_run.py`: **82 passed за 5.99 с**, пиковая память **1.64 ГБ**, Job Object cap **3.18 ГБ**. Лог: `logs/i10_criticality_homeostasis_final_20261204.log` (в файле также сохранены первые диагностические запуски; итоговый запуск завершился кодом 0). `py_compile` и `git diff --check` прошли. Полный pytest, обучение, генерация и checkpoint evaluation не запускались.

## 122. Итерация I11 — биологические часы и temporal causality (04.12.2026)

### Подтверждённые исправления

| Участок | Изменение | Проверяемый эффект |
|---|---|---|
| `enable_integrated_organism()` | При явном создании/переконфигурации сначала проверяется равенство event ticks химии и коры. При расхождении операция отказывает до удаления старого `life`; `chemistry.time_ms` больше не переписывается из номера cortical tick. | Состояние `time_ms=100, chemistry.tick=1, cortex.tick=0` не перематывается и прежний драйвер сохраняется. При совпавших event ticks физическое время 200 ms остаётся 200 ms после reconfigure. Закрывает F02 в части запрета немой перемотки; требует явного разрешения расхождения перед переходом. |
| `IntegratedOrganism.tick()` и `SparselyGatedCorticalMoE.step()` | `route_lock_ids` проверяются до physiology advance, смены shared cortical tick и cold/synaptic aging. | Повторяющиеся, некорректные и выходящие за диапазон экспертные ID вызывают отказ без сдвига химических часов, cortical tick, synapse aging, action context или mesh tick. Закрывает известный входной сценарий F07; общий rollback внутренних исключений остаётся незакрытым. |
| `IntegratedOrganism.present()` | Временное изменение `training_active` происходит после adaptive-dwell planning. Исключение планировщика не меняет learning gate и не продвигает физические часы. Ошибки внутри цикла тиков по-прежнему покрыты `finally`. | NaN в `dwell_value_signal` до первого тика оставляет исходный флаг обучения и часы неизменными. Закрывает F24. |
| `MinicolumnStateHierarchy.verify_causal_cone_transport()` | Oracle теперь начинает обе ветви с одного состояния, продвигает их общим префиксом, затем в момент `t_pert` добавляет возмущение только во вторую ветвь. Обновлены ожидания живой телеметрии и тестов. | До события `pre_causal_cone_error=0`, после события возмущение зарегистрировано. Это исправляет ошибочную причинную проверку F14; нейронные уравнения не менялись. |

### Что уже было исправлено в рабочем дереве

* F04: `SparselyGatedCorticalMoE.step()` уже вычисляет `missed_ticks` и до текущего события продвигает silent synaptic state на пропущенный интервал. Это проверяет `test_external_clock_gap_advances_silent_synaptic_time_once`.
* F25: `GenesisSynapse.step_het_syn_traces()` уже сбрасывает `pre_silence_ticks` при фактическом входном событии независимо от `adapt_tau`. Существующая регрессия проверяет событие при `adapt_tau=False`; код не менялся.

### Что осталось открытым

* F01: `OrganismPhysiology.tick` остаётся счётчиком вызовов, а `time_ms` — elapsed physical time. В штатном `Flat.step(dt_ms=N)` время развивается миллисекундными тиками; прямые API physiology и cortex не образуют универсальный atomic clock contract.
* F03: restore migration всё ещё синхронизирует `moe_cortex.global_clock_tick` к `chemistry.tick`, не перебазируя все зависимые timestamps. Не выбран источник истины для legacy snapshot с разными clock origins; автоматически вычитать offset небезопасно.
* F05–F06: recurrent population state/eligibility Mesh не интегрируются через пропущенные mesh ticks; LagPLV delays адресуются позициями кольцевого буфера и предыдущими active IDs. Нужна временная модель gaps и chemistry history, иначе выбранная аппроксимация может подменить физическую причинность.
* F08–F13, F15–F23, F26: остаются bAP-перенос при немедленном dormancy, ошибки разбиения cold-state/stride, phase-aware sleep clocks, conductance-based wakeup oracle, фактическая стоимость multirate, token/dwell/theta/Laplace/SWR event ownership и полнота minicolumn snapshot. Численные темпы и динамика не менялись.
* F07: ранняя проверка устраняет известный отказ router, но исключение после начала `life.tick()` всё ещё может оставить частично выполненный физический шаг; общая транзакция или fault-state требуют отдельного дизайна.

### Проверки

Добавлен `tests/test_v20_temporal_i11_regressions.py`; в `tests/test_v22_multirate_criticality.py` исправлен причинный oracle. Адресный набор через `tools/limited_run.py`: **98 passed за 5.53 с**, peak **1.61 ГБ**, Job Object cap **3.15 ГБ**. Лог: `logs/i11_temporal_acceptance_final_20261204.log`. `py_compile` и `git diff --check` прошли. Обучение и генерация не запускались.

Отдельная более широкая попытка с `tests/test_v20_integration.py` завершилась **6 failed, 65 passed**. Отказы относятся к другим проверкам runtime/generation: отсутствующие в тестовом fixture per-zone spikes, старое имя `_inference_cortical_step`, незаполненный decoder vocabulary, несовпадение ожидания о сбросе `broadcast`, отсутствие `_chemistry_policy_features` и устаревший ключ `full_dwell`. Они не затрагивают I11-изменения, но показывают, что этот integration-набор сейчас не является зелёной приемкой; в этой итерации они не менялись.

## 123. Итерация I12 — сон, SWR, консолидация и REM (04.12.2026)

### Проверенные findings и изменения

| Finding | Фактическое состояние / изменение | Проверяемый контракт |
|---|---|---|
| I12-F14 — qualified capture и защита памяти | В текущем `scco/replay_qualification.py` план захвата уже использует `learning_enabled` и `GenesisSynapse._mutable_weight_mask()`. Это исключает HARD и pinned контакты и сохраняет теги при запрещённом обучении. Реализацию не менял; добавлен регрессионный тест. | HARD, pinned и learning-disabled связи сохраняют fast/slow веса и теги побитно; обычный разрешённый контакт продолжает переноситься. |
| I12-F19 — pruning и повторное рождение mesh-ребра | Текущая `CorticalSynapticMesh.sprout_from_episode_traces()` уже различает активный дубликат (`target` совпадает и вес положителен), допускает повторное использование нулевого слота и обнуляет его eligibility. SWS также очищает eligibility удалённого ребра. Реализацию не менял; добавлен последовательный SWS→REM regression. | Ребро C удаляется SWS, его слот можно повторно занять по свежей трассе; старый eligibility не наследуется. |
| I12-F20 — CA3 pole-indexed state | Добавлен `DendriticPlateauMatrixReadout.retain_ca3_poles()`. Одна карта индексов одновременно уплотняет attractors, SDR, salience, episode trace и trace status; CA3 episode links сохраняются только если оба конца остались и перенумеровываются. SWS repair вызывает этот метод и сбрасывает `_apical_episode_cache`. | При удалении среднего полюса оставшиеся полюса извлекают собственные traces/status, а только сохранившиеся links указывают на новые индексы. Отдельная проверка запускает сам SWS sanitizer и подтверждает инвалидирование прежнего apical cache. |
| I12-F26 — старение одиночного эпизода | `ZiwagoOrganism._on_sleep_phase()` теперь вызывает REM для любого ненулевого числа эпизодов; `Hippocampus.sleep_cycle(rem=True)` делает то же. `rem_recombine()` уже умеет состарить cohort без образования пар, поэтому единственный эпизод переживает первый REM и может образовать old↔fresh пару после следующего wake. Для нулевого числа эпизодов отчёт указывает `no_episodes`. | Регрессии проходят через оба пути: production NREM→REM callback и публичный `Hippocampus.sleep_cycle`; затем добавляется свежий эпизод и появляется interleaved old/fresh pairing. |

### Проверки

Адресный набор через `tools/limited_run.py`: **51 passed за 4.70 с**, пик памяти **1.60 ГБ**, фактический Job Object cap **2.30 ГБ**. Лог: `logs/i12_sleep_swr_rem_acceptance_final_20261204.log`; он сохраняет и первую неуспешную попытку с ошибочным test fixture, и исправленный итоговый запуск. `py_compile` и `git diff --check` прошли. В успешном тестовом выводе остался warning: pytest не смог создать cache-файлы из-за уже существующего пути `.pytest_cache`; тесты завершились успешно.

### Что остаётся открытым

Это не полная acceptance сна. Не запускались полный pytest, обучение, checkpoint evaluation, generation и двухночный matched-awake эксперимент. Поэтому проверены адресные state/wiring-контракты, но не функциональное удержание знаний и не влияние на качество полезной генерации.

Следующий приоритет — I12-F13/F16/F21/F22: сохранение replay tag при нулевом переносе, причинность `replay_captures`, безопасность CA3 apoptosis repair и согласование oracle с действующим decoder. Затем — пригодность и provenance replay-целей (F06–F08, F11, F15), достижимость сна/SWR (F01–F05, F29) и функциональная ценность REM-ассоциаций (F24–F28). Численные пороги и длительности сна не перенастраивались.

## 124. Итерация I13 — ламинарные выходы и mesh-credit в кортикальной колонке (04.12.2026)

### Проверенные findings и изменения

| Finding | Фактическое состояние / изменение | Проверяемый контракт |
|---|---|---|
| I13-F01 — смешение L5/L6 в поле `l5_drive` | Исторический `l5_idx` оставлен без изменения: это нижняя треть (L5+L6), под которую размерены существующие HO/BG и другие потребители. Поле теперь явно документировано как legacy deep-layer output. `ColumnOut.formal_l5_drive` и `MoECortexOut.combined_formal_l5_drive` несут строгий анатомический L5; интегрированный dwell усредняет его отдельно. Опциональный `hipp_drive` принимает только ширину formal L5 и воздействует на `layer_slices["L5"]`, не на L6. | Старый `l5_drive` сохраняет старую форму и значения; strict L5 совпадает со срезом `L5`; CA1-вход меняет NMDA только в формальном L5. Новое поле является производным выходом, не сохраняется в checkpoint и не требует миграции.
| I13-F11 — Stranger’s Check не получает сигнала повторения | `recent_repetition_pressure` теперь по умолчанию отсутствует (`None`), а не представлен достоверным нулевым измерением. Барьер возвращает `stranger_check_available`; MoE передаёт этот статус в `MoECortexOut`, где штатный путь честно показывает `False`. Реального production-поставщика сигнала повторения не найдено; эвристика не добавлялась. Ветка порога prediction error остаётся отдельной действующей веткой pin. | Без источника repetition pressure проверка помечена недоступной и не срабатывает. При явно поданном значении тест подтверждает, что Stranger’s Check достижим.
| I13-F20 — общий population credit транслировался всем колонкам | Добавлен `CorticalSynapticMesh.project_population_credit_to_zone()`: транспонирование фактической разреженной прямой проекции зоны, `local[source] = Σ_slot weight[source,slot] × mesh_credit[target[source,slot]]`. `SpikingLanguageLoop.learn()` теперь адресует апикальный task credit каждой зоне через её собственную mesh-карту; существующий router gate применяется после проекции. Mesh сохраняет исходный time-resolved credit. Добавлена per-zone телеметрия нормы локального кредита. | Искусственно различные карты двух зон дают разные локальные сигналы для одного mesh credit; тест подтверждает значения обоих локальных receivers и неизменность отдельного mesh credit.
| I13-F21 — reset сохраняет предыдущие события | Текущая реализация `CorticalColumn.reset_state()` уже очищает `_last_s`, входные кэши, PV/SST/VIP, BCM-активность и event-local traces. Реализацию не менял; добавил регрессию для нулевого сброса и смены batch 1→2. | После повторного reset события предыдущего прогона и локальные traces равны нулю, кэши имеют новый размер batch, `_last_transition_available` выключен.

### Проверки

`py_compile` для изменённых модулей и тестов прошёл. Полный адресный набор по колонке, mesh credit и dwell evidence через `tools/limited_run.py`: **29 passed за 5.13 с**, пик памяти **1.62 ГБ**, Job Object cap **2.49 ГБ**. Лог: `logs/i13_column_acceptance_full_targeted_20261204.log`. Дополнительные две проверки production-статуса Stranger’s Check вместе с I13-контрактами: **14 passed**, лог `logs/i13_column_acceptance_targeted3_20261204.log`. `git diff --check` завершился с кодом 0; Git сообщил только стандартные предупреждения LF→CRLF для рабочей копии.

При запуске тех же четырёх затронутых файлов без фильтра прошли **58 тестов и 27 subtests**, остались **4 отказа** в старых проверках `tests/test_v19_spiking_language.py`: одна ожидает, что прежний `combined_l5_drive` непосредственно меняет decoder scores; две ожидают непустую generation при отсутствующем learned mesh vocabulary; одна вызывает удалённый параметр `auxiliary_logits`. Это несовместимые ожидания с текущим mesh-only decoder/API, а не отказ новых I13-контрактов. Они остаются видимыми и не были замаскированы.

### Что остаётся открытым

I13-F11 функционально не завершён: статус отсутствующего producer теперь явный, но реальный repetition-pressure сигнал ещё не определён и не подключён. Не решались I13-F02–F10, F12–F19 и F22–F23; в частности, laminar causal matrix, входные обходы FF-gain, provenance apical context, TRN mapping и полнота writer accounting требуют самостоятельных измерений. I13-F20 исправляет пространственное отображение task credit, но сохраняет имеющееся усреднение этого кредита по токенным тикам.

Не запускались обучение, checkpoint evaluation, generation и полный проектный pytest. Поэтому правки подтверждают адресацию и causal wiring, но не заявляют улучшения спайковой специализации или полезности ответов. Старые generation-тесты требуют отдельного обновления ожиданий под единственный mesh decoder до использования их как quality acceptance.

## 125. Итерация I14 — MoE, межколоночная сеть и Synaptic Mesh (04.12.2026)

### Сверка отчёта с текущим рабочим деревом

I14 был написан по архивному срезу `Ziwago18_v20_runtime_audit_20261204.zip`. Часть его выводов уже не соответствовала текущему дереву: до этой правки там уже были защита нулевых mesh-слотов от awake learning и нулевой строки от равномерного восстановления, правильная проекция REM zonal target в координаты Mesh, передача `task_modulation` в оба пути `SynapticMesh.learn()` и отдельная регрессия для последнего контракта. Эти пункты повторно проверены, а не переписаны.

### Исправленные разрывы

| Finding | Фактическое изменение | Контракт и покрытие |
|---|---|---|
| I14-F01 — коллизии семантических имён | Добавлен `stable_zone_state_keys()`: уникальные имена сохраняют старый ключ; дублирующиеся получают `zone:<index>:<name>`. `HomeostaticController` применяет эти ключи к SOC, измерениям, отчётам, intrinsic-plasticity, scaling и met-gain. Старое name-keyed состояние `CriticalityMonitor` и SOC явно разделяется между новыми ключами и отражается в `zone_identity_migrations`. Routing telemetry больше не перезаписывает одноимённые колонки и сообщает связь уникального ID с семантической меткой. Индекс устойчив при фиксированном порядке колонок и не добавляет checkpoint-поле. | Проверено для двух одноимённых зон: legacy измерения мигрируют, новые измерения остаются раздельными; telemetry содержит 16 ключей для 16 колонок, utilization суммируется к 1 после наблюдений. |
| I14-F05 — созданные +2 connectors не читались | Для каждой активной зоны читаются и суммируются оба настроенных входящих ребра `cid-1` и `cid-2`; каждый фактически читаемый connector получает свой локальный STDP вызов с исходной химической маской/gain. Повторяющийся modulo-self edge в топологиях меньше трёх зон не создаётся. | Импульс на обоих источниках приходит в целевой `x_fb`, оба edges присутствуют в telemetry и оба получают отдельный learning call. Production scale эффекта не замерялся. |
| I14-F11 — шумовой floor гасил LTD | Effective threshold для отсечения обновления теперь ограничен снизу амплитудой существующего LTD-члена `lr × f_mod × 0.06`; нулевое обновление остаётся нулём. Новый независимый learning coefficient не вводился. | На post=0 и активном pre отрицательное изменение проходит для штатного floor при нескольких `f_mod`; zero-gain и прежние connector тесты остаются в целевом наборе. |
| I14-F14–F16 — источник mesh-победы и eligibility | Mesh сохраняет отдельно `winner_zone` (лучшее зональное предложение) и ephemeral `final_source` (ID зоны, `-2` для рекуррентного победителя, `-1` для отсутствия сигнала); второй статус идёт в `ZoneEventFrame.mesh_final_source`. Зональная eligibility образуется лишь когда финально выбран соответствующий зональный путь, пропорциональна весу именно этого ребра и равна нулю для свободного слота. Рекуррентная eligibility образуется только при выборе рекуррентной ветви и учитывает вес конкретного активного edge. | Regression задаёт конкурирующий рекуррентный сигнал сильнее зонального: публикуются оба источника, зональный task trace не приписывается проигравшей зоне, recurrent trace остаётся. Отдельно проверена пропорциональность весам `0.25/0.75`. Это выбранный контур причинного credit, а не counterfactual-доказательство вклада каждого edge. |
| I14-F17/F18 — сохранность pruning | В исходном рабочем дереве уже действует `delta *= weights > 0`, а нулевые строки остаются нулевыми после нормировки; поведение оставлено. | Добавлен regression: обычное обучение после pruning не возвращает нулевое ребро и не воскрешает полностью пустую строку. |
| I14-F19 — координаты REM sprouting | В рабочем дереве уже ранжировался `fresh_mesh`, а не локальный `fresh` в качестве mesh target. Реализацию оставлено без изменения. | Добавлен перестановочный regression, где локальный нейрон 2 отображается в Mesh-нейрон 3; REM записывает адрес 3. |
| I14-F23 — credit на кадре, исключённом forward | После temporal transpose тот же per-tick winner mask, который обнуляет eventless mesh frame во входе decoder, применяется к локальному mesh credit до apical projection и `Mesh.learn()`. | Один из трёх кадров с eligibility принудительно лишается winner; его mesh task credit становится нулём, соседние кадры сохраняют ненулевой credit. |
| I14-F25 — task modulation | В текущем дереве `task_modulation=mod` уже передавался обоим вызовам mesh learning. Код не менялся; существующий контракт сохранён. | Сохраняется тест масштаба модуляции для mesh и apical receiver. |
| I14-F26 — `last_update_norm` | Метрика теперь считается по весам до и после clipping и row normalization, а не по proposal delta. | Равномерная добавка к `[0.5, 0.5]`, которая исчезает при row normalization, возвращает applied norm 0. |

Новые persistent веса или поля организма не добавлялись. `final_source` находится только в выходном объекте/кадре текущего вызова. Для F01 старые словари состояния мигрируют явно при первой регуляции, а число перенесённых значений попадает в отчёт.

### Адресная проверка

Для шести затронутых test-файлов (`test_homeostasis_review_regressions.py`, `test_v20_cortical_clock.py`, `test_v20_cortical_sleep_plasticity.py`, `test_mesh_vector_contract_v3.py`, `test_v20_mesh_i14_regressions.py`, `test_v20_local_plasticity_audit.py`) выполнен запуск через `tools/limited_run.py`: **93 passed за 5.42 с**, пик памяти **1.60 ГБ**, Job Object cap **2.85 ГБ**. Осталось безвредное предупреждение pytest о существующем `.pytest_cache` (`WinError 183`). Проверка task modulation теперь измеряет applied изменения после нормировки; exact 4× для них неверно требовать, поскольку row normalization нелинейна. `py_compile` прошёл для всех затронутых runtime и test-файлов; `git diff --check` завершился с кодом 0. Полный pytest, обучение, checkpoint evaluation и полезная генерация не запускались.

### Открытые пункты I14

* **F02–F04, F06:** специализация router по качеству задач, production-передача domain tag, согласование expert↔AST адресации и совместимость редкого top-k маршрута с доступностью входящих событий требуют отдельной трассировки/измерения.
* **F07–F10, F12–F13:** LagPLV всё ещё является синтетической фазо-rate статистикой без LFP-входа и доказанной направленной причинности; warm-up history и нулевые rate gate требуют отдельного исправления. F12 уже частично закрыт в рабочем дереве: `zone_f_mod` достигает connector writer, а тест проверяет continuous `f_mod`; полного измерения вклада gain в trained route нет. Временное окно connector STDP не добавлялось.
* **F20–F22:** рекуррентное состояние не блокируется тем же release gate, tie-break при равенстве отдаёт предпочтение индексу, а единичный zonal winner открывает весь pattern для текущего decoder. Решение требует уточнить, должна ли recurrence сама порождать допустимый decoder event.
* **F24, F27–F29:** локальное обучение не является точной производной через нормировку pattern direction; snapshots eligibility не несут версии адресов; batch API не обещает независимые branch trajectories; DHT exact-fact режим требует проверки реального DHT-сигнала. Это остаётся следующей архитектурной диагностикой.
* Не измерены полезность дополнительных connectors на обученном организме, качество специализации 16 колонок, устойчивость LagPLV и влияние правок на ответы. Значит, подтверждены корректность передач и attribution в малых тестах, но не улучшение генерации.

## 126. Итерация I15 — иерархия и пространственная адресация (04.12.2026)

### Подтверждённые правки

| Finding | Фактическое изменение | Контракт и покрытие |
|---|---|---|
| I15-F11 — expert ID превращался в ложный AST class | Удалено `active_expert_ids[0] % n_modules`. `AttentionSchema.step(actual_focus=None)` продолжает строить наблюдательное состояние, но не обучает classifier без целевого события из реальной подсистемы. Координата 4 старого AST-состояния очищается, а target больше не попадает во вход `state`. Неподтверждённый старый `w_pred` остаётся диагностическим, а TRN получает равномерный `alpha_ast` baseline до появления реального target. | Проверено: разные метки target при одинаковых наблюдениях дают одинаковый predictive state/probabilities; отсутствие target не меняет `w_pred`/`exp_acc`, а живой контур держит baseline priority. Это предотвращает ложные метки, но не задаёт будущую семантическую карту AST. |
| I15-F12 — 214/342 deep координат не читались GW | Только на deep-population → GW границе точечная линейная интерполяция заменена на `adaptive_avg_pool1d`; каждый исходный индекс попадает хотя бы в один output bin. Другие операции `resample()` не менялись. | Impulse-basis проверка охватывает все 342 координаты при сжатии в 64; постоянный вход сохраняется. Семантическое выравнивание deep-population и сенсорного candidate (I15-F13) этой правкой не решено. |
| I15-F17/F18 — общий deep MoE output назывался PFC | Добавлен адресованный текущий сигнал только от активных колонок с явным именем `*_PFC`; interoception получает этот сигнал либо `None`, а limbic использует его предыдущий тик в соответствии с порядком вызовов. Общий `l5_feedback` остаётся отдельным feedback-путём для HO/GW. | Unit regression исключает активность Syntax-эксперта из PFC-канала и сохраняет PFC deep width. Метрики улучшения поведения не снимались. |
| I15-F20/F21 — пространственные владельцы могли расходиться | `IntegratedOrganism.validate_spatial_contract()` выполняет read-only проверку до каждого tick и после restore migration: число зон/нейронов, Chemistry arrays, identity-порядок экспертов, mesh targets/weights/eligibility, laminar slices, LFP slices и FF/FB gain shapes. Обученные значения gain не перезаписываются. | Повреждённая LFP-геометрия отклоняется до сдвига часов. Валидатор проверяет уже восстановленное живое дерево; отдельный предзагрузочный анализ произвольного checkpoint payload пока отсутствует. |
| I15-F22 — одинаковый re-enable сбрасывал `life` | Повторный вызов с отсутствующим или эквивалентным конфигом теперь идемпотентен. При отличающемся конфиге пересоздание остаётся явным, а `life.migration` сообщает точный класс сброса; неоднозначный `knowledge_weights_preserved` заменён scoped-полями для корковых весов и основной химии. | Проверено сохранение идентичности `life` и эпизодного состояния для эквивалентного конфига; изменение конфигурации создаёт новый runtime и сообщает сбрасываемые системы. |

Новый persistent runtime field `pfc_feedback` хранит один tick адресованного PFC deep-сигнала для limbic-пути. Legacy снимок не содержит такой идентифицированной трассы: миграция инициализирует ноль и пишет `pfc_feedback_state` в `restore_migrations`, не переквалифицируя старый pooled trace как PFC. При этом старый `w_pfc_to_insula`, если он был обучен на pooled all-expert features, сбрасывается в `None` с отдельной записью `intero_pfc_projection` и `weights_changed=true`; следующая PFC-наблюдаемая активность создаст новый projection по существующему инициализатору. Это намеренный loss локального набора веса ради смены семантики входа, а не silent checkpoint migration.

### Адресная проверка

Запуск: `python tools/limited_run.py --ram-pct 35 --cpu-pct 35 --log logs/i15_spatial_regressions_20261204_final4.log -- python -m pytest -p no:cacheprovider --basetemp=logs/i15_pytest_tmp6 -q tests/test_v23_spatial_i15_regressions.py tests/test_v22_consciousness_thalamus.py tests/test_interoception_limbic.py tests/test_v22_beam_state_isolation.py`. Итог: **73 passed, 2 skipped, 1 warning за 10.69 с**, пик памяти **1.68 ГБ**, фактический Job Object cap **1.89 ГБ**. Warning — BA44-тест сообщает, что fixture-токенизатор не кодирует clause markers; к I15 это не относится. Первая попытка pytest столкнулась с `PermissionError` у системного `%TEMP%`; повтор с workspace `--basetemp` прошёл. `py_compile` и `git diff --check` завершились с кодом 0. Обучение, полный pytest, checkpoint evaluation и полезная генерация не запускались.

### Нерешённые findings

* I15-F01–F03 относятся к архивной hierarchy/observer path; они не подключаются в production и не импортировались.
* I15-F04–F10: порядок MoE/connectors, random delay geometry, глобальная индексная NO-диффузия, межслойная соседность и кольцевая TRN геометрия остаются явной инженерной геометрией. Их нельзя корректно переделать без целевой модели координат/границ; адресная замена требует отдельного дизайна и проверки эффектов.
* I15-F13–F16: нет доказанного семантического выравнивания GW candidates, slot identity зависит от call site, broadcast низкоранговый, а HO не адресует следующий эксперт. В этой итерации не добавлялись новые learned projections и не менялась mesh/routing policy.
* I15-F19: Relay→EC truncation/padding требует отдельного контракта сохранения сенсорных признаков; не переопределялось.
* I15-F11: AST supervisor намеренно приостановлен в production, пока не задана проверенная связь наблюдаемых subsystem events ↔ пяти AST sectors. Prediction остаётся в telemetry; TRN получает настроенный uniform floor, а не profile из недостоверно обученных весов. Полезность будущего profile на ответ не измерена.
* Пространственный validator исполняется перед forward и после restore migration, не до первой мутации внутри общего restore loader. Для произвольных checkpoint требуется отдельный preflight candidate-state validator. Нет измерений изменения полезной генерации и нет теста на реальном legacy checkpoint.

## 127. Итерация I16 — сенсорное кодирование и таламус (04.12.2026)

### Сверка и исправленные причинные разрывы

| Finding | Фактическое изменение | Контракт и покрытие |
|---|---|---|
| I16-F04 — modulo fallback отождествлял unresolved BPE IDs с базовыми токенами | `CompositionalVSABPEEncoder.decompose_to_base_tokens()` теперь сохраняет unresolved leaf ID. Если BPE-дерево отсутствует целиком или частично, `encode_token_id()` кодирует ID отдельным escape-SDR: module-0 tag выбирается вне всех базовых module-0 кодов, оставшиеся модули хранят ID как цифры по основанию `bins_per_module`. В пределах вычисленной ёмкости этот код инъективен относительно базовых и других unresolved SDR-кодов. OOV-отчёт больше не называет unresolved IDs базовыми листьями. | Синтетический BPE vocabulary проверяет root-missing и partial-tree случаи, точное SDR-различие от бывших modulo-alias и различие проекции в 64D. Полный production vocabulary scan и оценка возможных коллизий уже спроецированных кодов не выполнялись: GPT-2 `vocab.json`/`merges.txt` в текущем рабочем корпусе отсутствуют. |
| I16-F16 — сенсорика загрязняла `TRN.l6_dc` | `TRN.step()` принимает L6 и необязательную сенсорную коллатераль отдельно. Сенсорика может участвовать в TRN activity, но только L6 обновляет `l6_dc` и проходит L6 high-pass. `IntegratedOrganism.tick()` передаёт источники раздельно. Маркер `l6_dc_semantics_version=2` отличает новый baseline; `apply_restore_migrations()` обнуляет прежний смешанный baseline и пишет миграцию в отчёт. | При одинаковом суммарном входе 0.8 проверено, что `l6_dc` отражает только L6 (0.001 при L6=0.2; 0.003 при L6=0.6); многократная чистая сенсорика оставляет L6 baseline нулевым. Отдельно проверена legacy migration с отчётом и отсутствием изменения весов. Сила TRN-гейта не калибровалась. |
| I16-F20 — новый вход сбрасывал silence timer до wake-up проверки | FO использует возраст молчания до текущего события для детекции `wake_after_silence`, и только затем сбрасывает timer. Существующий 3× gain теперь адресован каналу, который действительно возобновил передачу после >50 тиков молчания. Добавлена телеметрия `wake_after_silence` и причина `silence_onset`. | Адресно проверены 0, 10, 49, 50, 51 и 100 тихих тиков: переход срабатывает строго после 50, увеличивает выход только на пробуждении и очищает timer. Это проверяет кодовый порог в тиках, а не физическую калибровку реального организма. |
| I16-F23 — production neural beam обходил phrase-boundary marker; marker не входил в branch overlay | Оба генератора используют `_mark_fo_phrase_boundary()`. Версия branch overlay 2 сохраняет состояние `life.fo` вместе с уже сохранявшимися SON/arcuate overlays; loader сохраняет чтение overlay v1. Пунктуационный marker поэтому восстанавливается только в соответствующей beam-ветви и потребляется её следующим физическим FO tick. | Контролируемый двухветочный beam тест проверяет пунктуационную и обычную ветви: после restore только первая содержит pending marker; её следующий `life.tick()` регистрирует ровно один boundary, вторая — ноль. Существующая проверка порядка beam-альтернатив также проходит. |
| I16-F26 — закрытый HO оставлял winner mask от прошлого входа | При закрытом BG gate `ThalamicHO.step()` очищает `winner_mask` до нулевого выхода. Это исправляет telemetry, не меняя передачу открытого пути. | Проверено: после активной передачи закрытие gate одновременно даёт нулевой сигнал и нулевую текущую карту победителей. |

### Проверки

Запуск: `python tools/limited_run.py --ram-pct 35 --cpu-pct 35 --log logs/i16_sensory_regressions_20261204_final2.log -- python -m pytest -p no:cacheprovider --basetemp=logs/i16_pytest_tmp4 -q tests/test_v24_sensory_i16_regressions.py tests/test_v22_beam_state_isolation.py tests/test_v22_consciousness_thalamus.py tests/test_v22_restore_chemistry_migration.py tests/test_v22_learning_sdr_dendrite.py tests/test_information_probe.py`. Итог: **95 passed, 2 skipped, 1 warning, 6 subtests passed за 6.85 с**, пик памяти **1.67 ГБ** при фактическом лимите **2.93 ГБ**. Warning — прежнее сообщение тестового BA44 fixture о неполном наборе clause markers. `py_compile` прошёл. `git diff --check` не сообщил whitespace-ошибок; Git вывел только обычные предупреждения о преобразовании CRLF для untracked рабочего дерева. Полный pytest, обучение, checkpoint evaluation и полезная генерация не запускались.

### Оставшиеся findings и ограничения

* **I16-F01–F03:** порядок BPE merges на реальных production assets, публичная нормализация/пустой stimulus и семантическая обработка неполных UTF-8 fragments требуют assets и multilingual acceptance; намерение этих API пока не задано достаточно точно.
* **I16-F05–F14:** VSA positional collisions, OOV helper как отдельный путь, фиксированная проекция, cache lifecycle, checkpoint validation, порядок агрегированного stimulus, амплитудная точность TTFS и LCA остаются без изменений. Это либо ограничения текущего представления, либо экспериментальные механизмы; их исправление меняло бы кодирование до измерения полного token→cortex information budget.
* **I16-F15:** scale-dependent TRN attenuation подтверждается формулой, но не измерен ущерб на обученном организме. Gain/drive не менялся: нет измеренного целевого диапазона и matched-state сенсорного критерия, поэтому компенсация могла бы просто поднять тонический шум.
* **I16-F17–F19:** остаток 50% DC, fail-open при нулевом AST profile и электротоническое распространение остаются условными архитектурными контрактами. Требуется решить, означает ли нулевой AST отсутствие внимания или нейтральное поле, и измерить gate-response до изменения коэффициентов.
* **I16-F21–F22:** `burst_ms` остаётся неиспользуемым полем, а расход `h_t` при закрытом выходном gate не переставлялся: TRN gate может означать постэффекторную блокировку локального события, поэтому сначала нужен согласованный контракт точки торможения.
* **I16-F24–F25:** spindle остаётся вне production sleep caller; HO Core оставлен soft-selected, поскольку переход к строгому WTA изменит контекстный сигнал, а не только метрику.
* **I16-F27–F28:** языковое action evidence не генерируется автоматически, пока нет проверенного отображения на семь action indices; порог BG=0.5 не менялся без цели и измерений FO/HO ratio около переключения.

Итерация закрывает конкретные source-identity, temporal-boundary и stale-telemetry дефекты. Полная I16 acceptance из 34 пунктов и причинное сохранение полезного сенсорного различия до ответа ещё не пройдены; полезность генерации после этих исправлений не утверждается.

## 128. Итерация I17 — гиппокамп и эпизодическая память (04.12.2026)

### Сверка и исправленные разрывы

| Finding | Фактическое изменение | Причинная проверка |
|---|---|---|
| I17-F03 — tie expansion нарушал DG sparsity | `Hippocampus.dg_code()` теперь размечает индексы `topk`, поэтому число активных гранул строго равно k и usage ledger учитывает только выбранные гранулы. | Нулевой EC при нулевых весах/порогах даёт ровно k активных гранул и ровно k единиц usage. |
| I17-F08 — константный CA3 вектор превращался в all-positive энграмму | Autoassociation и sequence writer пропускают пустой/постоянный паттерн; такой физический шаг сбрасывает predecessor. Парная запись отклоняется, если cue или target неинформативен. | После нулевого/постоянного входа `w_ca3`, `w_ca3_seq`, `w_ca3_assoc`, `n_stored` не меняются; sequence predecessor очищен. |
| I17-F13 — sequence updates могли пересекать read-only события и языковые запросы | `Hippocampus.step(learn=False)` завершает предыдущий обучающий сегмент; начало `_prepare_language_sequence()` также вызывает `reset_ca3_sequence()`. | Записи A и B с read-only шагом между ними не создают A→B update. |
| I17-F17 — текущий CA3 паттерн записывался до novelty comparison | Retrieval и CA1 mismatch теперь вычисляются по состоянию до наблюдения; текущая CA3 запись происходит после novelty/DA calculation. | Идентично инициализированные learning/read-only системы дают одинаковый same-input mismatch; только learning-система затем записывает. |
| I17-F20 — `training_modules` не изолировал нейронную гиппокампальную пластичность | Per-call `hippocampal_learning_override` проведён через `IntegratedOrganism.present()`, `present_fast()`, `tick()`, query preparation и token route. Он не создаёт persistent field. Запись language episode остаётся отдельной операцией на границе пары. | Проверен реальный Integrated tick с обоими значениями gate; отдельный training-wave тест проверяет, что `spiking`-only закрывает гиппокампальный writer, а `hippocampus`-only передаёт открытый gate в query и token paths. |
| I17-F24 — DHT context shard относился к времени записи ответа | Query-time `_context_ema` сохраняется вместе с EC/DG/CA3; `modality_codes()`, `store_episode()` и `record_credit()` передают и проверяют snapshot явно. | После последующих контекстных тиков индексированная четвёртая модальность совпадает с исходным query snapshot. |
| I17-F28 — repair принимал существующий, но чужой или повторно присвоенный DHT id | Link repair проверяет slot-code identity и не позволяет двум payload закрепить один id. Новые payload с query context сверяются по всем 4 shard codes; старые payload без него — по первым 3. | Перепутанные и повторённые id восстанавливаются в правильные уникальные связи без новых DHT записей. |
| Fast-path refresh telemetry не соответствовала выполнению | `present_fast()` делает полный `tick()` на каждом вызове. Удалены фиктивные `fast_hippocampus_refresh_interval` и `fast_hippocampus_refreshed_last_step` из telemetry; regression contract обновлён под фактическую семантику. | Три вызова fast path дают три hippocampal ticks; telemetry не заявляет периодический режим. |

### Проверки

`py_compile` прошёл для изменённых production modules и I17 tests. Адресный набор запускался через `tools/limited_run.py` с RAM/CPU лимитами 35% и включал `test_v25_hippocampus_i17_regressions.py`, memory honesty/repair/dual/integrated hippocampus и beam state isolation. Итог: **122 passed за 9.64 с**, пик памяти **1.65 ГБ** при лимите **3.92 ГБ**. Обучение, checkpoint round-trip и генерация не запускались.

Новые поля объекта и формы CA3/DG весов не добавлены. Новые языковые episode payload содержат необязательный 64-мерный `query_context`; старые payload остаются читаемыми, а restore migration явно сообщает число записей, у которых исторический query context восстановить нельзя. Checkpoint fingerprint после round-trip отдельно не измерялся.

### Оставшиеся findings и ограничения

* **I17-F01/F02/F04:** нулевой EC baseline, RMS-инвариантность амплитуды и отсутствие гарантированной причинной связи между encoding gain и CA3 learning требуют заданного контракта сенсорной достоверности и matched-state тестов; численные гейты не менялись.
* **I17-F05–F07:** входы нейрогенеза и замена использованных DG-гранул требуют владельца novelty/BDNF/stress сигнала и стратегии переноса/перепривязки CA3-памяти; простая блокировка замены может остановить нейрогенез.
* **I17-F09/F10/F15:** production analog cue и bipolar completion имеют разные представления; при пустой CA3 cue bias всё ещё выдаёт thresholded cue; fixed-point/ложный recall не калибровались.
* **I17-F11/F14/F18/F19:** `n_stored` остаётся числом write events; повтор состояния всё ещё может кодировать self-transition; CA1-проекции остаются случайными без обучающего writer; novelty DA остаётся пороговым бинарным actuator. Не менялись без измерений уникальных энграмм, длительности состояния и распределений familiar/novel mismatch.
* **I17-F12/F16/F21–F23/F26/F27/F29:** ограничения SWR filtering, концептуального контракта, REM/batch semantics, дедупликации, смешанных метрик и CA3 batch averaging остаются; изменения требуют отдельного контракта episode boundaries и обновления наблюдённого знания.
* **I17-F25:** основной episode buffer и DHT сохраняют независимые capacities. Авто-удаление DHT при вытеснении episode отложено: DHT также содержит semantic/PPR links, а соответствие каждого slot — episode ещё не вынесено в persistent identity map с restore migration.
* **I17-F28 legacy:** старые payload без query-time context невозможно точно переадресовать по 4-му shard постфактум; migration report явно сообщает число таких записей и сверяет первые 3 сохранённые модальности. Query-context binding действует на новые payload.

**Acceptance status: частичный проход.** Исправлены детерминированные дефекты DG sparsity, вырожденной CA3 записи, novelty order, module-only learning и адресной идентичности. Recall accuracy, familiar/novel discrimination, retention/interference, полезная генерация и поведение обученного checkpoint не измерялись; причинное качество CA1 novelty и ёмкость памяти пока не подтверждены.


## 129. Итерация I18 — Dual Hippocampus, VSA-DHT, HippoRAG и арбитраж памяти (04.12.2026)

### Сверка и исправления

| Finding | Фактическое изменение | Проверяемый эффект |
|---|---|---|
| I18-F07 — DG similarity учитывал общий inactive baseline как положительное совпадение | Для модальности shard 1 (DG) сравнение теперь использует Jaccard по координатам, отклоняющимся от известного квантованного нуля; общий нулевой support даёт 0. Dense shards сохраняют exact block equality. Sparse режим включён и при построении соседей, и при retrieval ranking. | Disjoint sampled DG supports дают старую raw equality >0.8, но sparse Jaccard = 0; identical support = 1. Обёртка проверяет, что storage и multiprobe передают sparse-режим только для DG shard. |
| I18-F13 — PPR произвольно стартовал с первого DHT episode при отсутствии seed | Удалены fallback в PPR на `next(iter(episodes_vsa))` и fallback `route_contextual_replay()` на первые четыре episode IDs. PPR и replay route возвращают пустой результат с `status="no_seed"`; при seeds — `status="seeded"`. `verify()` также передаёт статус вызывающему коду. | Не seeded-граф даёт пустой PPR при обоих порядках вставки; контекстный replay не тикает и не выбирает произвольные эпизоды. Явный seed по-прежнему распространяется по графу. |
| I18-F20 — EC cosine выдавался за CA3 resonance | Внутренний основной метод переименован в `_ec_similarity`; `_resonance` сохранён как совместимый alias. `verify()` возвращает `ec_similarity`, `similarity_semantics="max_cosine_similarity_over_stored_ec"` и старый ключ `resonance`. Арбитр принимает явное имя `ec_similarity`; legacy keyword сохранён. Причины теперь явно называют EC similarity. | Проверен known-identical EC query (score 1.0), равенство legacy alias и явного API, и эквивалентность решения арбитра на одинаковых числах. Integrated telemetry публикует явный ключ и семантику. |

### Что не менялось и почему

* **I18-F06/F09 (покрытие координат SBC-VSA и гарантия multiprobe):** адресный формат и retrieval topology требуют отдельного oracle-набора по каждой исходной координате, измерения recall/collision и оценки стоимости. Смена формата затронет индексы/старые snapshots; исправление наугад могло бы ухудшить извлечение и миграцию.
* **I18-F14 (передача PPR-only episode IDs в Pool C):** отложено до стабилизации seed quality, ranking и evidence lineage. Сейчас нельзя считать косвенный графовый кандидат достаточным свидетельством для языкового cue; автоматическое добавление расширило бы влияние ложных связей.
* **I18-F22 (исполнительное принятие/отклонение/перегенерация):** арбитр остаётся диагностической эвристикой. Нет проверенного критерия истинности черновика и независимого acceptance target, поэтому подключение его метки к генерации могло бы превратить похожесть запроса с памятью в ложное принятие.
* **I18-F26/F27 (абсолютная сила episodic cue и DA scaling):** поведение unit-normalized cue оставлено без изменения. Сырые DHT/Pool-C scores не калиброваны между источниками; до парного held-out измерения `ΔNLL`/целевого ранга нельзя вводить произвольную амплитуду или gate.
* Остальные замечания I18 по Laplace state, capacity, DHT shard semantics, ranking, retained recall, temporal alignment, Pool C position and provenance, replay order и cost accounting не исправлялись в этом срезе; требуют независимого контракта и адресных данных.

### Проверки и ограничения

Добавлены регрессии `tests/test_v26_memory_i18_regressions.py`; обновлены контракты в `tests/test_dual_hippocampus.py` и `tests/test_v22_memory_honesty.py` (старый top-score >0.9 частично получал ложный DG-вклад от неактивных координат). В итоговом объединённом адресном запуске I18/I19 набор из 7 файлов дал **165 passed за 6.14 с**, пик **1.62 ГБ** при лимите **5.99 ГБ**. `py_compile` прошёл. Полный pytest, обучение, генерация, checkpoint round-trip, качество retrieval и причинная полезность памяти на ответ не проверялись. Новые поля долгоживущего runtime-объекта не добавлены. I18 закрыта частично: устранены общий DG-ноль в similarity и произвольный PPR/replay seed, исправлена интерпретация EC similarity; решение арбитра всё ещё не управляет генерацией, а надёжность адреса и сила episodic evidence остаются невалидированными.

## 130. Итерация I19 — дополнительные системы памяти и удержание контекста (04.12.2026)

### Сверка production findings F22–F25

| Finding | Фактический статус в текущем дереве | Изменение / решение |
|---|---|---|
| I19-F22 — 64-мерный Bio-RWKV context сводится к общему скаляру перед апикальным воздействием | Подтверждено в `SparselyGatedCorticalMoE.step()`: `ap_ctx.mean() * 8` одинаково сдвигает `v_a` активных колонок; действие применяется после вычисления спайков текущего cortical tick. | Не заменял среднее новой ручной проекцией: у приёмных популяций нет установленного обучаемого отображения 64 → per-zone/per-neuron apical drive. Случайная/фиксированная матрица создала бы непроверенный путь. Для исправления нужны matched-state контексты с одинаковым mean, целевая рецепторная проекция и локальный обучающий сигнал; до этого векторный Bio-RWKV остаётся внутренним контекстом recurrence, а апикальный выход — rank-1 регуляцией. |
| I19-F23 — arbitration-mode считался DHT retrieval/offload, хотя DHT-вектор не поступает в Bio-RWKV | Подтверждено. В штатном `MoE.step()` `dht_exact_vec` не передаётся, так что даже выбранный override фактически использует RWKV-only. | `step()` возвращает `arbitration_effective_source` и `dht_exact_vector_present`; MoE сохраняет их в per-tick `ZoneEventFrame` telemetry. Добавлены точные alias-счётчики выбора режима и описание, что legacy `dht_offload_saving_fraction` не измеряет DHT-вызовы или экономию поиска. Сам DHT-вектор не подставлялся: действующий retrieved episode ID/Pool C tokens не являются доказанным 64-мерным DHT payload для данного контракта. |
| I19-F24 — stale FEP и tonic NE могли менять текущий topic flush | Старая соматическая/апикальная FEP-диагностика уже инвалидируется в `CorticalColumn.step(learn=False)`; текущий surprise использует `zone_prediction_error` данного MoE tick. Эта часть аудита уже устранена в текущем дереве. Оставшаяся ошибка подтверждена: tonic `organism_context["ne"]` назывался phasic NE, а legacy путь синтезировал `0.80/0.12`. | Phasic reset теперь читает отдельный `ne_phasic`; при отсутствии измеренного события значение равно 0. Legacy путь больше не придумывает phasic burst из surprise pin. Нынешний production chemistry не предоставляет отдельный phasic-NE сигнал, поэтому отдельный LC-event pathway остаётся OFF/отсутствующим. |
| I19-F25 — fatigue trace создавал отрицательное смещение и усиливал отрицательные состояния | Подтверждена асимметрия старого `r * (wkv_sharp - 0.15 * fatigue)`. | Fatigue теперь действует как неотрицательный multiplicative gain `r * wkv_sharp * max(0, 1 - 0.15*fatigue)`. Та же формула используется scalar и chunked recurrence; коэффициент не менялся. |

### Проверки и нерешённые пункты

Добавлены контракты в `tests/test_v20_cortical_clock.py`: симметрия fatigue, отличие DHT mode selection от реально инъецированного вектора и запрет считать tonic NE phasic, включая причинный контроль явного phasic события. Существующий expectation обновлён на отдельный `ne_phasic` field. Вместе с I18 retrieval/replay и FEP-inference regressions целевой прогон: **165 passed за 6.14 с**, peak **1.62 ГБ** под лимитом 5.99 ГБ; `py_compile` прошёл. Полный pytest, обученный checkpoint, held-out retention и полезная генерация не проверялись.

F22 требует проектирования и оценки содержательного per-zone/per-neuron apical projection; F23 требует отдельного доказанного контракта передачи retrieved DHT payload; F24 пока не имеет источника измеренного phasic NE. F19 остаётся открытым для confidence/domain-aware role binding. F21 — подтверждённая граница, а не повод включать прямое копирование токенов: проверять нужно held-out перенос через mesh-selected surface tokens. F26/F27/F29/F30 остаются открытыми для отдельной математики и временного oracle; экспериментальные SWM/NSM/TCC/PhaseVSA findings I19-F01–F17 этим срезом не изменялись.

### Последующий срез: F18–F21

| Finding | Статус и решение |
|---|---|
| I19-F18 — регистрация пары могла поглотить собственный residual filler до его обнаружения | Исправлен порядок `EmergentOntologicalRoleDiscovery.register_training_pair()`: STDP-поля пары наблюдаются один раз, discovery выполняется относительно уже зарегистрированных схем, затем добавляется новая schema record. Добавлена регрессия, где новый filler повторён в ответе: discovery теперь возвращает `mayonnaise → hollandaise`, а повторный поиск после регистрации закономерно пуст. |
| I19-F19 — role map теряет confidence, альтернативы и доменный источник | Подтверждённое ограничение, пока не менялось. Надёжное исправление требует версионированного формата evidence, миграции строкового legacy map и контракта выбора при полисемии; текущий discovery возвращает максимум одного кандидата на слот и не предоставляет schema provenance/domain label. Изменять map без этих данных означало бы вводить непроверенное ранжирование и рисковать восстановлением старых чекпоинтов. |
| I19-F21 — нет обратного token-pointer binding в обычном генераторе | Подтверждённая архитектурная граница, намеренно оставлена: role binding канонизирует запрос, но не подменяет токены декодера. Прямое включение pointer map нарушило бы контракт единственного mesh decoder. Полезность filler transfer ещё требует отдельного held-out теста, в котором оцениваются выбранные декодером surface tokens. |

Для F18 добавлена регрессия в `tests/test_v21_role_accumulation.py`; итог адресного прогона файла: **4 passed за 3.01 с**, пик **1.55 ГБ** при лимите **6.15 ГБ** (`logs/i19_f18_role_accumulation.log`). `py_compile` прошёл. Полный pytest, обучение, генерация и checkpoint round-trip не запускались. Pytest вывел предупреждение о WinError 183 при создании общей cache nodeids; сами четыре проверки прошли. Новых постоянных полей и изменений checkpoint schema нет.

## 131. Итерация I21 — Global Workspace и глобальная доступность содержания (04.12.2026)

### Исправленные implementation-контракты

| Finding | Фактическое изменение в текущем дереве | Проверка |
|---|---|---|
| I21-F03 — кандидаты сверх capacity меняли coherence первых сохраняемых потоков | Coherence field теперь строится по сигналам, которым доступны слоты. Overflow-кандидат вычисляется для собственного telemetry score, но не влияет на scores/запись первых K. Политика по-прежнему position-first; top-K selection не добавлялась. | Один и тот же префикс двух кандидатов даёт те же slot activations и slot state при наличии третьего overflow-кандидата. |
| I21-F08 — фазовый оператор зависел от числового wrap одной фазы | Среднее и согласованность фаз вычисляются через circular mean/resultant; `φ` и `φ+2π` эквивалентны. При нулевой resultant фазовый вклад нейтрален. Ошибка числа фаз теперь явная. | Эквивалентность `[0,0]` и `[0,2π]`; mismatch отклоняется до изменения состояния. Сам LFP phase source всё ещё не подключён в production call site. |
| I21-F09 — `coherence_weights` содержал ignition activations | `coherence_weights`/`last_coherence` теперь отражают candidate content/coherence score; ignition остаётся в `slot_activations`. | Отдельный тест проверяет, что шкалы и диагностические поля не смешаны. |
| I21-F11 — slot retrieval менял ключи для следующего slot и смешивал residual разных матриц | Все активные queries теперь оптимизируются относительно одного snapshot ключей, после чего результаты записываются вместе. `GWOut.energy` пересчитывается по финальной матрице. Step traces показывают локальный residual при фиксированных исходных ключах; они не являются доказательством глобальной Lyapunov-сходимости. | Внешний пересчёт residual активных строк по финальному `gw.x` совпадает с опубликованной суммарной энергией. |
| I21-F13 — неактивные/пустые строки входили в Hopfield softmax | Query и key matrix retrieval используют только строки с `gate > 1e-3`. | Ненулевая, но неактивная строка не меняет retrieval/broadcast активного slot. |
| I21-F15/F16 — отсутствующие строки не старели, нулевой candidate имел иной decay и мог запускать retrieval | Каждый непустой tick decays все слоты ровно один раз; валидные ненулевые входы обновляют позиционные slots, нулевые входы не записывают нулевой pattern. All-zero batch совпадает с отсутствием входа по decay, нулевому broadcast и отсутствию retrieval. | Контракты проверены для короткого candidate batch, нулевого кандидата и пустого списка. |
| I21-F17 — слоты ниже публичного gate threshold всё ещё попадали в broadcast | Broadcast теперь суммирует те же доступные slots, что возвращаются в `content` и участвуют в retrieval. Исторический slot с gate выше порога всё ещё может участвовать при новом ignition; отдельная provenance времени остаётся нерешённой. | Hidden low-gate slot не меняет broadcast. |
| I21-F29 — `GWOut.content` возвращал mutable views | Каждый content tensor теперь clone-снимок строки slot. | Ранее сохранённое `GWOut.content` остаётся неизменным после следующего вызова. |
| I21-F31 — часть аргументов проверялась после изменения состояния | `ne`, `beta_boost`, параметры retrieval, полная конечность каждого candidate и весь список фаз проверяются до device/dtype migration состояния. Разновеликие candidate widths pad-ятся отдельно; phase count mismatch и non-finite значения отклоняются. Candidate шире `d_gw` по-прежнему обрезается после проверки всех значений. | Ошибочные phases, `beta_boost` и NaN вне обрезаемого диапазона не меняют `x`, `gate` или energy history; ragged widths принимаются. |
| I21-F32 — test требовал удалённую семантику `present_fast()` | Устаревший тест заменён контрактом «один полный tick при закрытой пластичности» с восстановлением исходного `training_active`. | Тест проходит с действующей реализацией `present_fast()`. |
| I21-F10 — комментарий ошибочно называл `beta_gw` крутизной ignition | Комментарий конфигурации уточнён: `beta_gw` управляет sharpness softmax associative retrieval. Исполнительный оператор ignition не менялся. | Проверка кода и целевой suite. |

### Что намеренно не изменено

* **I21-F01/F02:** production по-прежнему передаёт два агрегированных positional sources; source IDs и четыре функциональных независимых канала не синтезировались без проверенных producers и ownership-контракта.
* **I21-F04/F05/F06:** ignition floor и потеря absolute input amplitude требуют распределений activation на рабочем организме, matched-state source reliability и критерия допустимой слабой, но содержательной активности. Новые пороги/коэффициенты без этих измерений не вводились.
* **I21-F07:** исправление circular formula не подключает LFP/PLV в integrated path; для этого нужен временной источник фаз с идентичностью кандидата, а не мгновенная фаза из несопоставленных модулей.
* **I21-F12/F14:** fixed-point residual не объявлен глобальной энергией системы; активные независимые слоты всё ещё ассоциативно смешиваются. Это может быть свойством интеграции, но требует задания retention/cross-talk acceptance, а не отключения Hopfield наугад.
* **I21-F18:** вывод архива о 214/342 непокрытых координатах устарел для текущего дерева: в I15 точечная интерполяция уже заменена на `adaptive_avg_pool1d`, и `test_workspace_compression_covers_every_deep_population_coordinate` проверяет ненулевое покрытие всех source coordinates. Остаточное ограничение — множество исходных координат агрегируются в те же выходные bins; coverage не означает сохранение адресной идентичности или независимого декодирования.
* **I21-F19/F20:** общий содержательный базис sensory/deep-population не установлен, а суммарный broadcast не сохраняет независимую читаемость slots. Исправление меняет представление и обучаемый путь, поэтому нужно проверить alignment, coverage/decoder attribution и независимую читаемость до изменения размерности или проекций.
* **I21-F21–F24:** sensory обход TRN, active-expert-only direct broadcast, смешанный pre-trace и amplitude/sparsity при upsampling не менялись. Нужны matched-state causal ablations и разделение connector/GW provenance; добавление broadcast всем 16 экспертам без доказанной пользы увеличило бы стоимость.
* **I21-F25–F28/F30:** смешение tick provenance, устойчивость полной GW–L5 петли, различие входов MetaHead при закрытом ignition, awake/replay/internal provenance и совместное владение слотами SON/integrated остаются открытыми.
* **I21-F31 partial:** диапазон NE намеренно не ужесточался, пока контракт нормировки chemistry не сверён для всех caller-ов; превышение `d_gw` сохраняет legacy truncation, но теперь значения в отброшенной части проверяются на конечность.

### Проверки и общий статус

`py_compile` прошёл для `workspace.py`, `config.py` и тестов. Targeted set: `test_v22_consciousness_thalamus.py`, `test_v21_cortical_evidence.py`, snapshot-overlap test, обновлённый `present_fast` test и I15 full-source-coverage regression — **46 passed, 2 skipped** за **5.61 с**, пик **1.68 ГБ** при лимите **5.93 ГБ** (`logs/i21_workspace_regressions_verified4.log`). Один тестовый warning сообщает, что fixture BA44 tokenizer не содержит clause-marker tokens; тест не упал.

Отдельный более широкий смешанный диагностический набор до финального узкого повторного прогона дал **100 passed, 4 skipped, 6 failed** (`logs/i21_workspace_regressions.log`). Шесть отказов вне изменённого Workspace-среза: `test_relay_reports_connected_phrase_boundary_and_unwired_spindle`, `test_beam_does_not_restore_state_before_first_viable_child`, `test_forced_hippocampal_refresh_is_explicitly_fast_path_only`, `test_language_generation_uses_pre_cortical_entropy_budget`, `test_restore_migration_centers_path_weights_once`, `test_trained_root_generation_can_keep_the_fast_path`. Узкий повтор после финальных правок Workspace прошёл; эти шесть отказов не замаскированы и в I21 не исправлялись. Полный pytest, обучение, checkpoint evaluation и полезная генерация не запускались. I21 остаётся частично принятой: исправлены локальные consistency, lifecycle, phase math, telemetry и snapshot defects, но достоверность ignition, полезность broadcast и сохранение нескольких независимых содержаний не подтверждены.

## 132. Итерация I22 — действия, мотивация и поведенческий кредит (04.12.2026)

### Подтверждённые исправления

| Finding | Фактическое изменение | Регрессия |
|---|---|---|
| I22-F08 — незавершённое evidence переживало bounded selection | `ZiwagoOrganism.select_action()` очищает evidence и частичный accumulator, если запрос завершился без ticket. Возврат из-за сна отличается от исчерпания бюджета полями `sleep_interrupted`, `budget_exhausted` и `selection_status`. Исключение также очищает незакреплённое предложение. | Бюджетный тест проверяет ровно три тика, нулевое evidence и нулевой accumulator; sleep-тест проверяет ранний выход и отдельную причину. |
| I22-F08 — committed evidence могло повторно сработать после expiry | При первом commitment `IntegratedOrganism.tick()` потребляет proposal evidence. Ticket остаётся владельцем action identity до settle/cancel/expiry; после expiry старое evidence не может создать новый ticket. | Живой tick создаёт ticket, проверяет очистку evidence, затем expiry и отсутствие повторного commitment на следующем tick. |
| I22-F19 — новый публичный выбор маскировался под старый pending ticket | `select_action()` при существующем ticket возвращает `pending_existing=true`, `new_commit=false`, исходный `decision_id` и статус `pending_existing`; не перезаписывает context/evidence и не продвигает часы. Ticket остаётся доступен для settlement/cancel. | Регрессия проверяет идентичность ticket, неизменность буферов и отсутствие дополнительного тика. |
| I22-F22 — BLA обучала текущий relay по ошибке предыдущего события | Текущая relay по-прежнему управляет эмоциональной активностью BLA, но ассоциативный весовой update получает предшествующий relay из `LimbicSystem.xt_prev`, согласованный с предыдущими `previous_error` и PFC feedback. На первом кадре без предшествующего relay обучение закрыто. Standalone `LimbicSystem.step()` сохраняет текущий кадр как default для обратной совместимости. | Один тест разделяет текущий response и кадр, принимающий ассоциацию; интеграционный тест проверяет передачу предыдущего relay и отключение обучения для первого кадра. |

Изменений checkpoint-схемы и новых постоянных полей не добавлено. Публичный `decision_id` и детерминированный `next_decision_id` не менялись.

### Границы и нерешённые findings

* I22-F05–F07 остаются открыты: commitment ещё не равен фактическому выполнению, штатный chat не имеет доверенного action outcome и не должен получать искусственную награду. Chat продолжает генерировать ответ при отсутствии commitment согласно существующей диагностической границе.
* I22-F01–F04 и F10 остаются ограничениями action authority: предложения в основном поступают от внешнего caller/символьного dispatcher; внутренние зоны не дают согласованных action proposals; scalar HO release не несёт семантический action ID.
* I22-F09 и F11–F12 не менялись: подготовительный HO release, использование live GPi при pending ticket и формула competition требуют matched-state измерений. Жёсткое блокирование генерации по одному BG решению не добавлялось.
* I22-F16–F18 и F21 остаются открыты: phasic DA не входит непосредственно в D1/D2 activity, глобальный reward trace не привязан к действию и текущим sleep/metabolic gates, BLA reward пока не action-specific.
* I22-F20 намеренно не менялся: восстановление `next_decision_id` вместе с ветвью нужно для детерминированного runtime restore. Защита внешнего receipt от повторного ID требует отдельного branch-external namespace/issuer и контракта сохранения/миграции; случайное UUID-поле внутри snapshot нарушило бы воспроизводимость.
* I22-F23–F29 и предложенный сквозной action-reversal эксперимент остаются исследовательскими задачами. Не добавлялись новые численные параметры, action-классы, reward targets или обучающие данные.

### Проверки и общий статус

`py_compile` прошёл для четырёх изменённых runtime-модулей и двух тестовых файлов. Целевой набор (`test_v20_action_lifecycle.py`, `test_v20_action_credit.py`, `test_interoception_limbic.py`) прошёл: **112 passed за 8.63 с**, пик **1.62 ГБ** при лимите **5.75 ГБ** (`logs/i22_targeted_regressions.log`). Дополнительный запуск с `test_v20_integration.py` дал **128 passed, 5 failed за 20.07 с**, пик **1.66 ГБ** (`logs/i22_action_lifecycle_regressions.log`); пять отказов находятся в тестах beam restore, forced hippocampal refresh, pre-cortical entropy budget, migration path weights и trained-root fast path, вне изменённых action/BLA путей. Их не замаскировали и не приписывают текущему срезу. Полный pytest, обучение, checkpoint load, полезная генерация и длительный sweep не запускались. Исправления закрывают три конкретных lifecycle/temporal findings, но не замыкают полный цикл `proposal → commitment → execution → observed outcome → learning`; поведенческая acceptance остаётся частичной.

## 133. Итерация I23 — дендритный языковой readout и кортикальные события (05.12.2026)

### Подтверждённые изменения

| Finding | Фактическое изменение | Регрессия / граница |
|---|---|---|
| I23-F04/F05 — обучающий и генерационный basal keys расходились на первых позициях ответа и в BA46/IOR истории | `ReadoutMath.basal_prefix_state()` стал общим построителем лагов и рекуррентного состояния. Пустые lag slots теперь нулевые; query занимает только текущий слот при пустом ответном префиксе; `h_prev` и `s_emitted` строятся по уже произнесённому префиксу. Оба response writers и production inference используют этот оператор. | Сравнивается один и тот же key builder на каждом teacher-forced префиксе. Это устраняет расхождение реализации ключа, но не доказывает полезность выученных ключей на held-out ответах. |
| I23-F09 — SWS pruning мог рассинхронизировать CA3 полюса и episode traces | Существующий `retain_ca3_poles()` уплотняет attractors, SDR, salience и trace-массивы согласованно, remap-ит ссылки и инвалидирует apical cache. | Регрессия находится в `test_v20_cortical_sleep_plasticity.py`; acceptance относится к сохранению идентичности записей после pruning, не к качеству recall. |
| I23-F11 — кэш apical retrieval не замечал изменение содержимого памяти при неизменном query | Cache key хранит точные query bytes; дополнительный memory stamp охватывает CA3 attractors/SDR/salience, episode traces/lengths и SDR usage, включая tensor identity, pointer, shape, dtype и mutation version. | Повторный идентичный query после регистрации противоречащего trace должен заново применить политику ambiguous. |
| I23-F12 — NREM writer обучал `w_swr_dend_out`, обходившуюся production apical path | При доступном CA3 cue generation вычисляет `apical_episode_code → apical_logits` с существующим `apical_replay_gain`, преобразует различающие оценки в контекстный embedding cue и передаёт его до recurrent Mesh. CA3 resonance сохраняет исходную роль масштаба cue. Если SWR аблирован, оценки недоступны или неразличимы, остаётся прежний episode-trace cue. SWR оценки не добавляются к decoder logits и не меняют словарь. | Контролируемый тест изолирует `w_swr_dend_out`: learned mapping меняет pre-mesh вход; выключатель возвращает trace cue; нулевая матрица также возвращает trace cue. Тест использует stub decoder, поэтому сдвиг реального mesh score distribution и языкового качества не заявлен. |
| I23-F23 — равные оценки readout превращались в ненулевую нормированную подсказку | `_language_score_context()` возвращает нулевой cue для нулевых/равных score-векторов и score-словарей; различающий ranking остаётся контекстным входом. | Негативные, нулевые и равные положительные оценки проверяются отдельно. |
| I23-F24 — basal matrix нельзя было выключить отдельно от остальных readout-каналов | `readout_basal` добавлен в независимую channel mask, которую inference передаёт в `ReadoutMath.readout_components()`. Default сохраняет существующее включённое поведение. | Есть прямая проверка, что basal компонент исчезает при его выключении, тогда как маски readout core/SWR/bank независимы. |

### Что остаётся открытым

* **I23-F10:** CA3 SWS sanitizer по-прежнему оценивает полюса legacy позиционным оператором. Менять pruning decision без matched-state сравнения legacy/current ключей и независимой полезности полюсов опасно: удаление/сохранение памяти может поменяться без обоснованного критерия.
* **I23-F12 — функциональная acceptance частична:** доказан путь `w_swr_dend_out → pre-mesh cue`, но не его влияние на реальные mesh scores или held-out ответы после NREM. Нужен matched-state прогон реального loop с включённым и обнулённым SWR банком после одинакового replay; decoder остаётся единым.
* **I23-F26:** обученная `w_ba44_bridge` всё ещё не подключена в основном frame-context пути. Её добавление отложено: необходимо отделить provenance обученного bridge от уже действующего symbolic/frame cue и исключить дублирование контекста до причинной абляции.
* F01–F03, F06–F08, F13–F22, F25, F27–F34 и недостающие end-to-end acceptance пункты этой итерации не объявляются закрытыми. В частности, apical cue всё ещё адресуется абсолютной позицией, score концентрации остаётся некалиброванной и не равна надёжности, а обучающая цель дендритного банка не совпадает с полной mesh decision objective.
* Исправления train/inference key parity не подтверждают полезность нового представления, а подключение SWR cue не является свидетельством улучшения генерации. Для этого нужны held-out matched-state ΔNLL/rank и mesh/event telemetry; обучение, checkpoint evaluation и большая генерация в этой итерации не запускались.

### Проверки и общий статус

Изменены `readout_math.py`, `readout.py`, `parts/banks.py`, `organism/flat.py` и добавлен `tests/test_v23_readout_contracts.py`. `py_compile` прошёл для пяти изменённых Python-файлов. Целевой набор (`test_v23_readout_contracts.py`, `test_v20_cortical_sleep_plasticity.py`, `test_parts_review_fixes.py`, `test_v22_readout_parts.py`) прошёл: **25 passed за 4.81 с**, пик **1.60 ГБ** при лимите **4.82 ГБ** (`logs/i23_verified_regressions.log`). Полный pytest, обучение, restore реального checkpoint и полезная генерация не запускались. I23 остаётся частично принятой: исправлены представление ключа, cache lifecycle, нулевая evidence-подсказка, независимая basal ablation и причинное pre-mesh чтение обученной SWR-матрицы; качество ответа пока не измерено.

## 134. Исправления I24 — генерация, VTE и исполнение языковой траектории (05.12.2026)

Исходный reviewer-аудит I24 относится к архиву `Ziwago18_v20_runtime_audit_20261204.zip`. Этот раздел фиксирует проверенные изменения рабочего дерева после аудита. `README_SCCO_I24.md` описывает отдельный эксперимент State-Invariant Spike Compilation и не является отчётом по генерации.

### Исправленные контракты

| Finding | Изменение | Проверяемый эффект / граница |
|---|---|---|
| I24-F01/F02 | На завершении поиска активные и EOS-завершённые ветви ранжируются вместе. Статусы `terminal`, `completion_success`, `eos_selected` и `finish_reason` разделены; eventless/invalid ветвь не считается успешным EOS. | Контролируемые ветви проверяют общий score-ranking и отдельное значение EOS. Это не меняет стандартный публичный режим 1×1 и не доказывает полезность широкого beam на данных. |
| I24-F03/F04 | Neural beam length score использует количество scored decisions, а не длину непосчитанного старого prefix. В этом же пути synaptic support усредняется по всем решениям, включая EOS, и отдельно выдаётся non-EOS среднее. | Продолжение не получает искусственно менее отрицательный score за старый prefix. Support остаётся score-derived величиной, а не физической когерентностью или мерой качества. Агрегатор отдельного weights-only fallback здесь не менялся. |
| I24-F05 | Перед выбором проверяются размерность, ширина полного decoder vocabulary и конечность logits. Некорректный вектор получает явный статус и не порождает token decision; удалён абсолютный порог `-1e5`. | Есть тесты на NaN/Inf, несовпадающую ширину и большие конечные отрицательные logits. |
| I24-F10–F12 | Branch-local evidence отделён от общего снимка состояния: ветви несут собственную копируемую историю, а после VTE фиксируется только выбранная. `winner` отделён от выбранного token ID; публичный результат различает decoder decision IDs и поверхностные token IDs. | Регрессии проверяют независимость sibling evidence и восстановление пустой/EOS-only ветви. Полный произвольный mutation audit всех writers не выполнялся. |
| I24-F13/F14 | Continuation запускается только после learned EOS. Причина завершения и EOS-статус финального результата относятся к последнему сегменту, а не наследуются от первой генерации. | Покрыто тестами continuation и empty continuation. Контракт о том, должен ли EOS входить в следующий prefix, остаётся открытым. |
| I24-F21–F23 | Teacher-forced scoring следует production query preparation (`fast=True`, n-grams выключены), считает только позиции с реальным mesh event, отдельно сообщает покрытие и допускает target из decoder vocabulary без требования присутствовать в dendritic bank. | Eventless позиции не получают фиктивный argmax, NLL, rank или accuracy. Это согласует измерительный путь, но не делает его тождественным по физическому бюджету каждому варианту генерации. |
| I24-F25 | Пустой VTE-кандидат получает нулевое представление вместо вектора произвольного token ID 262. | Проверено, что отсутствие кандидата даёт нулевой вклад. |
| I24-F18 | Код не менялся: exception-safety прямого `present()` уже обеспечена существующим try/finally контрактом. | Не приписывается текущей итерации. |

Агрегаторы `_measure_surprise`, `measure_language_diagnostics` и P0 generation harness теперь используют число реально scored mesh events, сообщают target/event coverage и отделяют eventless примеры. Для старых отчётов без token trace harness сохраняет явно помеченный режим `legacy_case_aggregate`; он не смешивается с новым событийным знаменателем.

### Открытые пункты и ограничения

* **I24-F06/F07:** токен, выбранный последним решением, ещё не проходит физический reafferent шаг до следующего запроса; лимит остаётся лимитом decoder decisions, включая отдельное EOS-решение, а не лимитом поверхностных токенов.
* **I24-F08/F09:** расширенный private beam с arcuate substitution не прошёл отдельную acceptance на идентичность surface prefix; `language_conflict` по-прежнему описывает концентрацию одного decoder distribution, а не конфликт независимых источников.
* **I24-F15:** граница continuation после EOS пока не специфицирована однозначно; текущий continuation не добавляет EOS в surface prefix.
* **I24-F16/F17:** dwell назначается до дополнительных физических тиков и опирается на pre-cortical/TDR неопределённость, а не на финальный mesh confidence. matched-state эксперимент не проводился.
* **I24-F19/F20:** текущий token window может пересечь переход в сон; lightweight branch restore не транзакционализует все sleep/homeostatic writers. До определения writer policy увеличивать ширину поиска небезопасно.
* **I24-F24:** grounding остаётся лексической/диагностической проверкой и не доказывает достоверность отношений.
* **I24-F26:** часть публично принимаемых `kwargs` всё ещё не поддерживается конечным генератором; интерфейс не расширялся без согласованного контракта.
* **I24-F27:** online dopamine imprint до создания beam snapshot остаётся наблюдательным side effect генерации.
* **I24-F28:** исторические тесты спайкового readout и удалённого API не полностью согласованы с текущим контрактом; их нельзя считать успешной acceptance, пока причины не классифицированы и ожидания не обновлены по фактическому wiring.

### Проверки и общий статус

Добавлен `tests/test_v24_generation_contracts.py` (**8 passed за 3.74 с**, пик 1.57 ГБ при лимите 4.61 ГБ, `logs/i24_only_verified.log`). Объединённый набор из I24, I23, V20 integration, P0 channel harness и V19 language tests завершился **97 passed, 3 failed, 27 subtests passed за 25.51 с**, пик 1.67 ГБ при лимите 4.57 ГБ (`logs/i24_regression_final_verified.log`). Три незакрытых отказа:

1. `V19Tests.test_both_real_spikes_and_l5_change_token_scores` — старое ожидание, что legacy `combined_spikes`/`combined_l5_drive` отдельно сдвинут projector scores; причинный путь требует отдельной проверки на актуальном spike decoder.
2. `V19Tests.test_checkpoint_persists_loop_ledger_shield_bank_and_moe` — крошечный one-pair training fixture после restore выдаёт пустой текст. Это реальная незакрытая граница полезной генерации, а не ошибка, скрытая статусом EOS.
3. `V19Tests.test_spiking_learning_uses_shared_counterfactual_error` — fixture передаёт удалённый аргумент `auxiliary_logits` в `SpikingLanguageLoop.learn()`.

`py_compile` и `git diff --check` прошли. Полный pytest, реальная загрузка checkpoint, обучение, автономная генерация и matched-state оценка VTE не запускались. Исправления устанавливают более честную принадлежность решения, состояния и метрик; улучшение полезной генерации не заявляется.

## 135. Исправления I25 — диалог, композиция, смысловая связность и обобщение (05.12.2026)

Проверены пункты аудита `Ziwago v20 — итерация 25` (I25-F01–F24) по действующим маршрутам диалога, обучающей обёртке, причинному графу, grounding и генерации. Исправлены только проверяемые разрывы с однозначным контрактом. Это не acceptance полезной генерации и не доказательство обобщения.

### Исправлено

| Находки | Реальное изменение | Что теперь гарантируется и границы |
|---|---|---|
| I25-F01/F02 | `ConversationalDialogueState` получил отдельный ограниченный журнал `observed_turns`. Штатный assistant history route и внутренний episodic recall читают наблюдавшиеся реплики. `record_observed_turn()` также обновляет счётчик, домен, вектор истории и недавние полюса из доступных данных. | Recall возвращает именно «что было сказано», с отдельным `evidence_kind`; он не повышает ответ до проверенного факта. Запись происходит на обычном assistant `_finalize()` вне evaluation. Прямой вызов core без assistant не пишет этот диалоговый журнал. |
| I25-F03/F15 | `ZiwagoBiologicalSNNAssistant.reset_session()` очищает диалоговое состояние и переводит текущие `user_identity` assertions в `superseded`; одинаковое утверждение может быть явно актуализировано повторным вводом. | Старые утверждения остаются в provenance, но не проходят grounding как текущие факты. Изоляция полного состояния между произвольными пользователями не реализована: у записей нет обязательного `user_id/session_id`, общие знания и другие внешние памяти не очищаются. |
| I25-F04 | Чтение имени привязано к запросу «моё имя / кто я», а запись — к явной декларации в начале реплики (`my name is` / `call me`). | Упоминание имени третьего лица или имени объекта больше не попадает в этот маршрут; многословное имя сохраняется. Парсер остаётся англоязычным и эвристическим, это не полноценное распознавание ролей произвольного текста. |
| I25-F05 | Прямой assistant write синхронизирует `user_name`, identity pole и источник; предыдущие identity assertions supersede-ятся. | Устранено расхождение при изменении имени. Структурированного профиля person/name/project/preference нет; identity pole по-прежнему один. |
| I25-F06 | Внутренний memory recall больше не выдаёт фиктивные имена активных колонок, resonance=1, uncertainty=0 или SON-EOS. Assistant history recall помечен как маршрут без физического decoder. | Недоступные для этого маршрута измерения возвращаются как отсутствующие/невычисленные, а не как успех. Это исправляет телеметрию, не спайковую генерацию. |
| I25-F07 | Ontology wrapper регистрирует только train-пары с минимум двумя response IDs, которым основной trainer присвоил `partially_trained` или `fully_trained`; изолированные arms не запускают этот совместный ontology learner. | Validation/test, короткие и не допущенные/не обновлённые пары не попадают в ontology через верхнюю обёртку. Статус обучения берётся из результата core trainer, а не выводится из наличия элемента в iterable. |
| I25-F14 | Second-hop retrieval отбрасывает начальный вектор, если он не соответствует принятому CA3 attractor identity (порог существующей проверки — `0.9999`). | Произвольный raw query vector больше не становится началом второго hop без admission в первом. Этот контракт сужает recall и сам по себе не доказывает полезность multi-hop. |
| I25-F16 | Текстовый fallback grounding требует полного совпадения нормализованной source clause; подмножество слов из более сильного утверждения больше не подтверждает ослабленную оговорку. | Структурный graph entailment остаётся отдельным путём. Текстовый режим теперь намеренно консервативен и может отвергать корректные перефразировки. |
| I25-F17 | Нормализация конфликта сопоставляет `cause` и `is sufficient for` в sufficient-causal relation checks. | Противоположная полярность этих эквивалентных отношений попадает в конфликт и не считается пригодным доказательством. Это не общий онтологический решатель эквивалентности. |
| I25-F18/F19 | Counterfactual parser не превращает «A fails to produce B» в глобальное `do(B=False)`; условия, распознанные в запросе, передаются в propagation. Неоднозначная интервенция получает явный статус и неизвестный исход. | Отказ одного источника не отменяет иных производителей; неподдерживаемый разбор не маскируется как факт. Поддерживаемые шаблоны языка ограничены правилами парсера. |
| I25-F22/F23 | Production analogy теперь рендерится лишь при однозначном mapping и успешном proof/grounding. При переданном live graph проверяются полнота ledger и актуальность исходных edge ID/status/source/time/conflict. | Неоднозначная либо устаревшая запись не озвучивается как единственная аналогия. Проверяется текущесть provenance исходных рёбер; это формальная проверка соответствия графов, не экспериментальный transfer знаний. |
| I25-F24 | `ContentFormComposer` отказывает, если восстановленный filler label отличается от исходного role filler, даже когда результирующая строка лексически закрыта. | Исправляется контракт экспериментального composer; основной neural generator этим не заменён и не подтверждён. |

### Оставшиеся ограничения I25

| Находки | Почему не исправлялись в этой итерации |
|---|---|
| I25-F03 | Нужна явная модель владельца знаний: `user_id/session_id`, политика общей/персональной памяти и миграция сериализованного состояния. Текущий reset решает только локальную наблюдаемую историю и user identity assertions. |
| I25-F05 | Один вектор идентичности не кодирует множество типизированных персональных фактов. Его замена без выбранного контракта entity/property/conflict была бы новым memory subsystem. |
| I25-F08/F09/F10/F11 | Полярность локального обучения онтологии, контекстная многозначность ролей, сохранение исходной идентичности при канонизации и верхний предел всей онтологической памяти требуют отдельной модели и измеримого target. Сейчас безопасно закрыт только data admission I25-F07. |
| I25-F12/F13 | Clause splitting и лимит двух полюсов могут терять отношения и ограничения запроса. Для фикса нужны relation-preserving parse/query representation и оценка на многоклаузных held-out примерах; точечная правка эвристик дала бы неподтверждённое семантическое поведение. |
| I25-F20 | `ground_simulation()` подтверждает воспроизводимость заявленной модели, но не истинность причинной модели в мире. Источники не содержат независимого ground truth; статус `truth_verified_externally=False` сохранён и является корректным. |
| I25-F21 | Текущий Dreamer доказывает структурное соответствие уже зарегистрированных графов; он не демонстрирует перенос нового вывода на unseen family. Это требует отдельного held-out transfer protocol, а не изменения wording/grounding. |
| I25-F23 | Live ledger отвергает отсутствующие, конфликтующие, superseded и изменившие provenance рёбра. Проверка не является криптографической неизменяемостью графа и не доказывает экспериментальную валидность его исходных утверждений. |

### Проверки и общий статус

Добавлено 15 адресных проверок в `tests/test_v25_dialogue_generalization_contracts.py`; обновлены ожидания причинного теста и composer fidelity. Один тест pathway-credit переведён со старого ожидания callback в проверку фактического контракта: legacy additive learner возвращает `retired_single_mesh_decoder` для unified mesh и не меняет веса.

Запуск через `tools/limited_run.py` с лимитом 45% RAM / 50% CPU: **62 passed за 5.60 с**, пик **1.89 ГБ** при лимите **4.69 ГБ** (`logs/i25_regressions_final.log`). `py_compile` и `git diff --check` прошли. Не запускались полный pytest, обучение, checkpoint load, длительный sweep или генерация на реальной модели. Следовательно, оценка полезности ответа и переноса на новые примеры остаётся открытой.

# **136. Ziwago v20 — I26: current-target credit and replay provenance**

**Review source:** `C:\Users\yarma\.codex\attachments\d19f9e66-7628-4c81-89f6-ecdc346a7516\Вставленный текст.txt` (audit of the 2026-12-04 archive). This section records fixes made in the current workspace, not changes to that archive.

## Fixed

| Finding | Change | Verified boundary |
|---|---|---|
| I26-F01 — IDs outside the loaded vocabulary could enter supervised writers | `flat.py` now validates every train pair's stimulus and response IDs against `_id_to_token_raw` before counters, reward updates, vocabulary expansion, or memory writes. Validation/test pairs are still filtered before admission. | Unknown stimulus and target IDs both raise `ValueError`; the regression compares counters, reward baseline/events, readout and mesh vocabularies, and memory-record count before/after rejection. `TokenizedDialogPair` remains tokenizer-independent and therefore cannot perform this vocabulary check itself. |
| I26-F11 — eventless or out-of-scope targets could inherit an old `last_loss` | `SpikingLanguageLoop.learn()` reports no current loss on disabled/gated paths. The trainer now uses only the return value from the current target update. Eventless EOS creates no replay-priority item; a hippocampal episode can still be stored with neutral error `0.0` and an explicit `eventless` receipt. Hippocampus-only training records `not_computed_by_scope` and does not use historical SLL loss as replay priority or episode error. | A controlled sequence of two scored targets followed by eventless EOS retains losses `0.25`, `2.0`, `None`; EOS is absent from replay and its stored episode has neutral error plus the EOS receipt. A separate hippocampus-only test starts with stale `last_loss=4.25` and confirms no replay entry or inherited episode error. |
| I26-F12 — replay cue and error target were not co-addressed | `MoECortexOut.presented_input` carries the exact vector passed to the recurrent mesh. The trainer stores this vector as the replay cue and attaches `pair_id`, target position/ID, observed prefix, mesh-event availability, loss status/value, and cue source. The final language episode preserves the EOS receipt. A compatibility fallback to the query vector is labelled explicitly and is used only when a caller supplies a legacy output object without `presented_input`; the production path sets the field. | Same-state training test asserts replay cue equals `presented_input` at that token and that two different target prefixes remain distinct in receipts. This establishes provenance, not replay reconstruction fidelity after sleep. |
| I26-F17 — update telemetry compared proposals with actual deltas | SLL now reports actual post-write delta norms for projector, temporal encoder, and mesh-vector encoder alongside existing proposal norms. Wave telemetry exposes separate `*_applied_delta_norm_sum` fields. The current Synaptic Mesh learner already measures its norm after clipping and row normalization. | A direct local-learning test compares each actual-delta field to the matrix difference measured around the update. These are parameter deltas, not evidence that objective or held-out prediction improved. |

## Validation

Added `tests/test_v26_training_credit_contracts.py` with five focused regressions. Related integration, hippocampus, and language-credit tests pass through `tools/limited_run.py` at 45% RAM / 50% CPU: **42 passed in 12.52 s**, peak **1.75 GB**, cap **4.52 GB** (`logs/i26_training_credit_final.log`). `py_compile` and scoped `git diff --check` pass.

A wider exploratory run also exposed three failures in old `test_v19_spiking_language.py` expectations outside this patch: `test_both_real_spikes_and_l5_change_token_scores` expects legacy `combined_spikes`/L5 inputs to affect the decoder; `test_spiking_learning_uses_shared_counterfactual_error` passes the retired `auxiliary_logits` argument; and `test_checkpoint_persists_loop_ledger_shield_bank_and_moe` gets an empty generated string from its tiny fixture. The first two conflict with the current single-mesh-decoder contract; the third remains a real small-fixture generation failure and is not resolved by these provenance changes. They are not represented as passing.

No checkpoint was loaded, no training or real generation was run, and the full suite/I26's 23-item acceptance list was not run. Thus this iteration proves input validation and event attribution only; it does not prove learning improvement or useful generation.

## Remaining I26 work

| Findings | Not changed in this slice | Reason / next evidence |
|---|---|---|
| I26-F02–F04 | Intrinsic/module-only writer isolation; corpus-side writers; vocabulary-context mutation | Need a declared separation between task-specific updates, intrinsic plasticity, observed-source knowledge, and decoder/context vocabulary. Blindly gating all biological plasticity by one module flag would change the organism's learning semantics. |
| I26-F05–F06 | Reward-baseline saturation and differing quality-hint meanings | Needs a shared outcome/reward contract and measured writer-specific deltas; no new reward signal was invented. |
| I26-F07–F09 | Recovery-step, partial-pair and deferred-writer admission | These are lifecycle/commit-policy decisions. This slice deliberately does not pretend streaming local plasticity is an atomic pair transaction. |
| I26-F10 | Multi-clause train/inference query mismatch | Requires a shared clause-pole operator and matched-state coverage; changing query composition without that comparison could alter retrieval semantics. |
| I26-F13–F16 | Dwell-scaled credit, Fisher/`f_mod`, MCA cross-row protection, DCC proxy/time/retention | Each needs an independent causal contract and same-state measurement; no coefficients were retuned from code inspection alone. |
| I26-F18–F19 | Pair status and actual curriculum coverage | Existing status text already says `fully_trained` means at least one update per requested module, not mastery. Correct completion accounting needs processed-target and withheld-target counts across gate closures and curriculum schedules. |
| Useful generation | Tiny-fixture generation remains empty in the broader check | Requires first-token/decoder-path diagnosis on an initialized model, separate from whether replay credit provenance is now correct. |

## 137. Ziwago v20 — I27: SCCO causal review and functional-credit binding

**Review source:** `C:\Users\yarma\.codex\attachments\5b103d62-546e-47d2-9c19-5e4b62bfda56\Вставленный текст.txt` (review of the 2026-12-04 runtime archive). The changes below are in the current workspace. The archive itself was not edited.

### Closed or clarified

| Finding | Current implementation | Evidence and boundary |
|---|---|---|
| I27-F09 — EpisodeLedger must obey native write authorization | The current `EpisodeLedger.capture()` already checks both `learning_enabled` and `_mutable_weight_mask()` during planning and repeats the authorization check immediately before writing. No duplicate fix was added. | A new regression covers both a locally disabled synapse and a pinned contact: neither fast nor slow weights nor episode claims change while blocked; capture succeeds after authorization is restored. This validates the current SCCO writer contract, not every future writer. |
| I27-F11 — shortlist hides omitted functional candidates | `UnifiedCredit.review()` now reports tracked episodes, episodes with surviving eligible mass, shortlist size, actually evaluated candidates, candidates omitted from evaluation, and shortlist entries left unevaluated. Legacy `unreviewed` now counts every available-but-unevaluated episode, including mass-ranked items outside the shortlist. | A two-episode/one-slot regression checks that the omitted episode is visible. The selector still ranks by mass; this change makes that limitation measurable and does not make the selector functionally complete. |
| I27-F12 — proposal identity covered FF weights only | `UnifiedCredit` now requires an `operator_binding` callback. The proposal stores the combined FF physical binding and caller-provided operator fingerprint. Review rejects callbacks that fail to restore either binding; sleep capture rejects a proposal if the operator fingerprint changed after review. | Regression changes only the test decoder fingerprint after review and verifies `stale_functional_binding` with no weight mutation. The I-19 native harness fingerprints its mesh/vector and temporal encoders, token map/projector, router, recurrent mesh connections, inter-column weights, BioRWKV projections, cortical FF/FB/REC weights, interneuron projections and dendritic projections. This is a declared parameter set for the I-19 harness, not a universal fingerprint of all runtime physiology or global organism state. |
| I27-F13 — numerical NLL can be credited without a mesh decision | Added `FunctionalEvaluation(losses, mesh_events)`. The review callback must return this typed contract. Eventless rows carry `None`, never a numeric NLL. An eventless baseline blocks the review; an eventless ablation is marked unavailable and cannot receive positive gain or be selected. `run_unified_19.py:native_losses()` now reads `SpikingLanguageLoop.last_spike_nonzero` after each prediction and follows this contract. | Regressions cover eventless baseline, eventless ablation, and rejection of the old untyped loss list. These establish availability gating in the I-19 evaluator; they do not prove the eventful scores improve language generation. |

### Remaining I27 findings

| Findings | Status / next evidence |
|---|---|
| I27-F01/F02 | Shadow coincidence semantics and SEM capacity adaptation remain design/experimental questions. Require the paired release-gate and A→B→A tests from the review before changing the compiler or slot identity policy. |
| I27-F03/F07 | Cold-memory binding to trained host sources and raw-tensor ABA history remain caller/isolation boundaries. Need a host-generation contract and tests across distinct trained hosts and intervening raw writes. |
| I27-F04 | Early AdaptiveMesh REC chronology is not changed. Its acceptance should remain separate from the later I-35/I-36 `ActionOutcome` contract. |
| I27-F05/F06/F08 | Net-growth attribution misses useful weakening, endpoint attribution loses update history, and sparse recording still scans densely. Each needs a dedicated learning-utility or cost contract; changing the ledger representation in this slice would broaden the scope beyond the confirmed capture/review boundary. |
| I27-F10 | Individual FEC ablation still cannot detect redundant or jointly sufficient groups. Group ablation requires a defined candidate-set and compute budget; no grouped causal semantics were inferred from individual scores. |
| I27-F12 | Callers other than `run_unified_19.py` must provide a complete fingerprint for the operator used by their evaluator. The API requires a fingerprint but cannot prove that a caller included every relevant learned parameter. Dynamic membrane/chemical state is deliberately excluded from the I-19 parameter fingerprint and is restored around evaluation. |
| I27-F14/F15 | Global sleep exemption and virtual-tick accounting remain as reviewed: they do not yet quantify per-zone physiological effects or total wall-time/RAM/ATP cost. No physiological exemption policy or compute conversion was invented. |
| I27-F16/F17 | Repeated-observation reliability is not ground truth, and the I-35 permutation test has a narrower null than arbitrary absence of interaction. These are evidential/statistical limits; they need independent oracles and calibrated null controls, not code relabeling. |
| I27-F18/F19 | CUSUM's 0.5 reference and reuse guard remain unchanged. The review gives analytical counterexamples, but threshold replacement needs seed-level false-alarm, missed-change and latency calibration. |

## 138. Ziwago v20 — I28: integrated lifecycle, phase ownership, and causal telemetry

**Review source:** `C:\Users\yarma\.codex\attachments\731bef2a-fa4e-4df5-aff8-c5a80348471b\Вставленный текст.txt`, auditing the 2026-12-04 runtime archive. The archive and `Ziwago18original` were not modified. Several I28 findings were already closed in the current workspace; the table distinguishes those from changes made in this iteration.

### Closed or clarified in the current tree

| Finding | Current implementation | Evidence / boundary |
|---|---|---|
| I28-F02 — adaptive dwell could read stale DA after reward | `IntegratedOrganism.allocate_dwell_budget()` now reads the current physiology bundle. `last_tick` effective DA is not allowed to shadow reward state changed since the preceding physical tick. | The source path is fixed. The reward-to-dwell matched-state measurement from the review remains the behavioral acceptance test. |
| I28-F03 — applied and post-tick plasticity gates shared one interpretation | `IntegratedOrganism.tick()` now records raw-after-advance, applied-current-tick, post-tick-global, and post-tick-effective gates separately, with explicit temporal labels. | Regression forces process-S across threshold after cortical work: the completed tick reports its applied gate while both post-tick gates are zero. This proves the reporting boundary, not a change to the already-completed tick. |
| I28-F04 — competing `met_gain` writers | Current code gives interoception ownership when enabled; the homeostatic controller receives `allow_met_gain_updates=False` in that mode and reports the owner. | Wiring ownership is explicit. Long-horizon regulator interaction still needs matched-state measurement. |
| I28-F05 — chemistry OFF could leave stale distributed fields | The current integrated tick clears `_no_ltp_field` and `_vol_eject` before cortical processing when chemistry actuation is disabled; the distribution path also clears them. | Existing ablation regressions cover the ON→OFF stale-field boundary. |
| I28-F06 — calcium attribution lost its source zone | `OrganismPhysiology.advance()` accepts `ca_by_zone` and records zone-specific calcium load signals; `IntegratedOrganism.tick()` supplies the prior tick's per-zone observations. | Existing physiology regressions cover zonal input and output attribution. |
| I28-F07 — automatic dwell route lock crossed an awake phase boundary | Inferred locks are now tagged as awake-window policy. `tick()` removes them after physiology advances into another phase, including on the transition tick; `present()` does not recreate a lock after leaving awake. Explicit caller-supplied route locks retain their explicit scope. | New regressions cover lock expiry across a multi-tick window and removal before the transition tick reaches cortical routing. Replay/source-switch lifecycle beyond the phase boundary still needs a dedicated policy. |
| I28-F09/F10 — sleep admission and lifecycle callbacks | `sleep_cycle()` now refuses to run when either core or integrated learning is disabled. Natural phase callbacks still reset/update sleep-bout telemetry; SWR/SWS/REM writers check both learning scopes and report `learning_disabled` rather than writing. | Regressions verify rejected explicit sleep, stale-report reset, NREM observations, and no SWR/SWS/REM write admission while one learning scope is closed. |
| I28-F13 — training-only somatic error could persist into endocrine feedback | Current column inference invalidates somatic/apical training diagnostics. `MoECortex` includes only diagnostics marked available, while the current neuron prediction error is separately computed for its own decision path. | Code inspection confirms the stale-training-diagnostic path is no longer carried forward. The full matched-history endocrine comparison in I28 was not run. |
| I28-F14 — driver reconfiguration reopened frozen synapses | Removed the unconditional loop that set every FF/REC/FB synapse's `learning_enabled=True`; reconfiguration preserves each existing local permission. | Regression freezes a mixed set of permissions, reconfigures the integrated driver at aligned clocks, and verifies all permissions remain unchanged. |
| I28-F16 — invalid route override could partially advance a tick | Existing validation in `IntegratedOrganism.tick()` and `SparselyGatedCorticalMoE.step()` rejects invalid IDs before physiology, clocks, or cortical aging mutate. | Existing `test_v20_temporal_i11_regressions.py` neutral-state regression covers invalid IDs. |
| SWS pole-sanitization positional bound | The historical sanitizer generated up to 40 positions while indexing the readout's stored `pos_phase_vecs`; small/current readouts can own only 16. Generation now stops at the available positional table. | `FlatV20Tests.test_sleep_cycle_v20` exercises the SWS path with the small readout and completes; the generated fragment is truncated to at most eight tokens downstream. |

### Still open: architectural contract or measurement required

| Finding | Status and next evidence |
|---|---|
| I28-F01 — global, effective tick, and post-window DA differ | These are distinct signals with different owners and timing, not safely interchangeable values. Add typed per-writer receipts (ActionGate, cortex, Mesh, post-window learner) and measure their same-window effects before changing reward semantics. |
| I28-F08 — `present()` combines window aggregates with final-tick state | Documented API ambiguity remains. A follow-up should give window aggregates and `last_tick` state explicit nested scopes without breaking callers that need final-tick fields. |
| I28-F11 — Flat and `ZiwagoOrganism` sleep writer coverage differs | Ownership remains split: Flat exposes the integrated core lifecycle, while the wrapper owns cortical SWS/REM callbacks. Decide whether the wrapper is mandatory for durable sleep writes or move writer ownership into one layer before claiming equivalent sleep behavior. |
| I28-F12 — criticality gain fans out to cortex, memory, and motivation | This is an intervention with several downstream effects, not automatically a defect. Run the proposed same-initial-state gain ablation and report relay, memory states, limbic outputs, and cortical events separately. |
| I28-F15 — `neuromodulation_enabled` and `chemistry_actuation_enabled` have different scopes | Keep as distinct controls until their public contract is clarified. Add scope-specific telemetry and matched ON/OFF checks; do not merge them into one flag by naming convention. |
| I28-F01/F08/F11/F12/F15 | No training, checkpoint restore, long sweep, or end-to-end generation was performed in this slice. No useful-generation or behavioral-quality claim follows from these wiring changes. |

### Verification

Added `tests/test_v28_system_integration_regressions.py`. The new regressions cover awake-window route-lock expiry, same-tick phase transition routing, applied versus post-tick plasticity-gate telemetry, sleep-cycle learning admission, disabled sleep lifecycle reporting/no-writer behavior, and preservation of local synapse permissions on driver reconfiguration. The focused run covered these tests plus SWR gating and the two sleep-cycle regressions: **9 passed in 67.51 s**, peak **2.00 GB** under the 4.51 GB Job Object cap (`logs/i28_system_integration_focused.log`). A broader selected composition run had **20 passed and 2 failed** before the SWR fixture was corrected to provide its documented local-zone adenosine source; the corrected SWR/replay cases pass in the focused run. One unrelated pre-existing failure remains in `FlatV20Tests.test_generation_v20`: its untrained tiny fixture has an empty learned decoder vocabulary and correctly raises `The mesh decoder has no learned vocabulary; train the new architecture first.` No checkpoint generation, training, long sweep, or end-to-end useful-generation claim follows from this systems-lifecycle verification.

### Verification boundary

Focused SCCO tests passed: **24 passed** (including both authorization subcases) through `tools/limited_run.py`; maximum observed test-process memory **1.60 GB** under the configured process cap (`logs/i27_scco_causal_verified.log`). Two bounded native probes also passed: the I-19 operator fingerprint changes when `w_projector` changes (`logs/i27_operator_binding_probe.log`, peak 1.50 GB), and `native_losses()` returns event availability consistently with NLL availability for one live presentation (`logs/i27_native_event_gate_probe.log`, peak 1.52 GB). `py_compile` and whitespace checks passed. No training, checkpoint load, long sweep, or end-to-end generation was run. The FEC API remains an opt-in experimental evaluator; this change does not connect SCCO to ordinary `chat()` or make a claim about useful generation.

# **140. Ziwago v20 — I30: rebase генерального причинного синтеза на текущий runtime**

**Review source:** `C:\Users\yarma\.codex\attachments\7e38b1b5-a575-400e-adf9-0cf96ddd95f4\Вставленный текст.txt`, which synthesizes the 2026-12-04 archive. Its 14 root groups are a useful causal map, not 14 new independent defects and not a status report for the later workspace. The attachment itself says its acceptance packages are **0/12** and that it did not run pytest, generation, checkpoint load, or training.

## Current-tree reconciliation

| I30 root | Current-workspace evidence | Status after rebase |
|---|---|---|
| R01 — mutation permission | Several named paths have since been tightened: organism-level ontology learning uses actual admitted/updated pair receipts; sleep callbacks and `sleep_cycle()` check both core and life learning scopes; SCCO capture checks both synapse learning permission and mutable-contact masks. | **Partially closed.** There is still no single typed mutation-permission oracle covering every native writer and every mode. Do not treat isolated guards as complete A01 acceptance. |
| R02 — transaction identity | I29 now covers evaluation mutation+replacement repair, distinct object owners, shared role-dictionary reattachment, evaluation-save rejection, and language-branch observer invalidation. | **Partially closed.** Recovery after a general object-graph restore failure and global atomic checkpoint loading remain open. |
| R03 — address identity | The current AST path explicitly avoids the invalid `expert_id % sector_count` mapping and waits for real sector supervision. The I29 mesh-checkpoint validator now checks token-map bijection and projector width. | **Partially closed.** CA3/DHT/topology remapping and generation-safe sparse identities still need their own oracle. |
| R04 — clock/freshness | The stale training-only somatic error is marked unavailable during inference and excluded from downstream aggregation. I28 documents the updated gate/measurement boundaries. The remaining token-clock mismatch was reproduced by inspection: `IntegratedOrganism.present()` performs multiple physical dwell ticks, while token-mode `DualHippocampus.tick()` advanced theta once per physical call. | **One specific defect fixed here** (see below); other dependent timestamps and source-tick contracts remain open. |
| R05 — competing control owners | I28 assigns `met_gain` to interoception when that subsystem is enabled and disables the competing homeostatic writer in that scope. | **Partially closed.** Shared actuator deltas and joint stability under matched perturbations are not established. |
| R06 — transmission versus learning | Current cortical clock advancement spends `u_syn` independently of the durable-learning gate; externally clocked columns call `advance_time(..., spend_resource=True)`. Synapse learning avoids repeating externally owned physiology. | **Core integrated path is wired.** Full transmission parity across standalone, integrated, evaluation, and sleep paths remains an A05 measurement rather than an assumed property. |
| R07 — representation loss | The dimensionality/rank arguments in I30 are valid, but do not by themselves establish loss of task-relevant information. | **Open as an empirical question.** Use paired discriminative stimuli at each encoding boundary; do not infer semantic loss from dimension ratio alone. |
| R08 — train/inference objective parity | Training and generation now use the shared `_prepare_language_query()` / `_prepare_language_sequence()` path for query construction. The teacher-forced evaluator checks `mesh_event_available` before scoring a token and reports event coverage separately. | **The cited central query and eventless-score counterexamples are stale in this workspace.** Full matched-state feature/logit parity and teacher-forced versus free-run prefix effects remain unmeasured. |
| R09 — local credit | The current trainer passes the current token's `current_loss` to replay and records an explicit receipt; it no longer credits replay from a stale `last_loss`. | **That specific defect is closed (I26).** The functional value of approximate upstream local credit still needs the A08 matched-state objective test. |
| R10 — selected/executed/reported result | Eventless teacher-forced rows are excluded from NLL/accuracy; generation reports `no_mesh_event` as a distinct finish cause. | **Partially closed.** The complete relation among selected token, event receipt, branch commit, EOS and final report still needs A07. |
| R11–R14 | Provenance, sleep retention, action outcome learning, independent utility and full-system stability have no new end-to-end evidence from the archive or this pass. | **Open.** These are acceptance claims, not safe targets for speculative code changes without their independent oracles. |

## I30-R04 fix: theta advances on token events, not dwell microticks

`IntegratedOrganism.present()` now marks only its first physical tick as the token event. `present_fast()` marks its single tick as a token event. In `ThetaClock` token mode, non-token physical ticks expose the held phase without incrementing the token counter; `baseline` and `fast` modes continue to advance in physical time. Raw `IntegratedOrganism.tick()` calls default to no token event, which keeps sleep and internal physical ticks from silently advancing a token-domain clock. The theta telemetry now reports `clock_domain` and `clock_advanced`.

Added `tests/test_i30_token_clock_boundary.py`: a three-tick dwell advances token theta once, a one-tick presentation advances it once, a raw physical tick does not advance token theta, and physical theta modes continue to advance. This is a clock-domain correction; it does not claim improved recall or answer quality.

## Recommended next sequence

Keep the I30 dependency order. First complete **A01 Mutation Permission Oracle** and **A02 Causal State Equivalence Oracle** with writer enumeration and fail-injection cases. Then proceed to A03/A04 address and clock acceptance, A05/A07 transmission and execution parity, and only then A08 applied-credit utility. The proposed **0/12** full-system acceptance status remains unchanged; existing regressions close individual contracts but do not replace those packages.

## Verification

`py_compile` passed for `dual_hippocampus.py`, `integrated.py`, and the new regression file. Through `tools/limited_run.py` at 45% RAM / 50% CPU: **8 passed in 3.27 s**, peak process memory **1.56 GB** under a **4.41 GB** cap (`logs/i30_token_clock_boundary.log`). No training, checkpoint load, long sweep, or generation-quality evaluation was run.

# **139. Ziwago v20 — I29: transaction rollback, checkpoint authority, and branch identity**

**Review source:** `C:\Users\yarma\.codex\attachments\3ae023d7-18e4-4b62-83f9-366dbc89df94\Вставленный текст.txt`, auditing the 2026-12-04 archive. This section records the current workspace state after the I29 fixes; it does not claim the archived source itself was modified.

## Fixed in the current tree

| Finding | Change | Evidence and boundary |
|---|---|---|
| I29-F01 — evaluation could repair an old large tensor but leave a replaced live owner corrupted | `flat.py:evaluation_context()` restores changed disk-backed source tensors before reloading the runtime snapshot, so the current owner receives the pre-evaluation values. | Regression mutates a 512×512 tensor and replaces its live attribute during evaluation; the post-context live owner equals the baseline. This covers the identified mutation+replacement counterexample. |
| I29-F03 — restore exception could bypass disk repair and delete recovery data | Evaluation now attempts disk-backed repair even when graph restore raises, and preserves/detaches the backup artifact when the full runtime restore fails. | Failure injection verifies the original large tensor is repaired and a recovery artifact remains on disk. **Residual:** the broader Python object graph can still be partially restored; there is no general fail-closed unusable-organism state yet. |
| I29-F04 — distinct saved runtime objects could collapse onto one aliased current object | `moe_cortex.load_runtime_tree()` now reuses a current Python object at most once per saved object identity; later independent saved IDs get distinct instances. | Regression supplies two saved `SimpleNamespace` identities and one shared current target, then verifies distinct restored owners and values. |
| I29-F06 — outer and inner evaluation rollback could split the shared content/form role dictionary | `organism_core.evaluation_context()` restores the outer v19 state after the inner core rollback. | Regression verifies `content_form_role_dictionary is role_filler_binder.role_dictionary` after evaluation. |
| I29-F07 — checkpoint validator inspected flat copies that the runtime loader later discards | `evaluation/gates.py` now validates the nested authoritative readout maps and `w_dend_out` before release of redundant flat fields, and requires flat/runtime vocabulary agreement. | A valid outer mapping with a conflicting inner mapping is rejected. This validates the readout authority path; it is not a full semantic validator for every nested runtime module. |
| I29-F08 — mesh-language checkpoint could pair a projector with a malformed vocabulary/configuration | `SpikingLanguageLoop.validate_state_dict()` checks token-ID uniqueness, exact token↔column bijection, projector width, architecture dimensions, and finite decoder/encoder tensors before restore. | Regressions reject a non-bijective map, width mismatch, and NaN projector. Empty vocabulary remains valid only with a zero-width projector. |
| I29-F17 — candidate saving could publish temporary evaluation state | Both `save_candidate()` and `save_self_contained_checkpoint()` reject saves while the wrapper or core is in evaluation. | Regression covers direct core save, wrapper save during core-only evaluation, and wrapper evaluation; no output path is created. |
| I29-F19 — same-clock language branch restore could leave a stale external SCCO session valid | `load_language_dynamic_state()` increments `external_scco_epoch` before mutating the restored trajectory. | Regression confirms an existing `ShadowSession` is disabled with the host-restore reason after same-state language restore. |
| Empty continuation beam — branch commit demanded a dynamic snapshot despite there being no selected tokens | `_commit_continuation_beam()` returns an empty token list before attempting to restore branch state. | Existing `test_second_sentence_continuation_commits_its_dynamic_state` covers both non-empty commit and empty continuation. |

## Still open or not generalized

| Finding | Current disposition |
|---|---|
| I29-F02 — raw storage writes can evade tensor version counters | Version counters remain the low-cost evaluation detector. Arbitrary `.data`, NumPy alias, external-process, or ABA writes are not universally intercepted. The supported runtime contract must forbid such writes; a strict full-content audit mode remains future work. |
| I29-F03 — complete recovery after graph-restore failure | Disk-backed large tensors survive and are repaired, but a failure after partial object-graph restore can still leave small Python/runtime state mixed. A reliable fix needs staged construction or a fail-closed lifecycle contract, not another tensor-only rollback. |
| I29-F05 — shared `dict`/`list` identity and tensor-view/storage relationship | F06's specific shared role dictionary is reattached; the serializer does not yet provide a general identity contract for mutable containers or arbitrary views/storage aliases. |
| I29-F09 — loading a malformed checkpoint into an already-live organism is not globally atomic | No broad preflight/staged loader was introduced. The full envelope has multiple mutating modules and late failures; a safe solution needs a no-mutation validator for every subsystem or staged organism construction. |
| I29-F10 — preloaded payload release mutates the passed dictionary | The existing memory-saving loader still consumes redundant keys in-place. This one-shot ownership behavior is not yet formalized in the public API, and preserving caller reuse may retain substantial tensor references. |
| I29-F11 — `use_fp16=True` does not quantize authoritative runtime tensors | Flat compatibility copies may be FP16 while the nested runtime remains FP32. The option's name/contract and actual file-size behavior need a separate explicit lossless-vs-quantized format decision. |
| I29-F12–F14 — restore policy, temporal migration, and DHT reconstruction | These were not changed here: each can alter modern experiment policy or temporal/associative relationships. They require source-version-aware migrations and dedicated round-trip fixtures, not a heuristic normalization patch. |
| I29-F15–F16 — process-global tokenizer state and corpus cursor source identity | No instance-scoped tokenizer/cache or corpus-manifest cursor contract was added in this transaction-focused slice. These need interleaved-host and changed-corpus continuation tests. |
| I29-F18 — low-level saver has weaker publication semantics than `save_candidate()` | The low-level saver remains replaceable and uses its existing `.pt.tmp` path. It is not treated as an immutable experimental-candidate API; collision and overwrite policy remain to be made explicit. |

## Verification

Added `tests/test_v29_transaction_identity_regressions.py`. The focused regression set plus beam-state isolation, checkpoint-memory tests, and the existing evaluation rollback test passed: **34 passed in 6.67 s**, peak process memory **2.16 GB** under a **4.48 GB** Job Object cap (`logs/i29_checkpoint_branch_compat.log`). The run used `--basetemp=logs\pytest_i29_temp` because the default Windows pytest temp location denied access in this sandbox. `py_compile` passed for all touched Python files. No checkpoint was loaded, no training or long sweep was run, and no claim about generation quality follows from these transaction/checkpoint checks.

## 141. Единый реестр отложенных задач после 30 итераций аудита

**Срез по текущему дереву на 05.12.2026.** Это сведение открытых и частично подтверждённых пунктов I01–I30, а не утверждение, что каждый пункт из архивного ревью всё ещё является багом. Повторяющиеся находки объединены по общему причинному контракту; исходные номера Ixx-Fxx и подробные наблюдения остаются в соответствующих разделах выше. `Частично` означает, что локальная регрессия или проводка уже есть, но сквозной эффект пока не доказан.

| Приоритет | Открытый контур и источники | Почему не закрыт | Следующий конкретный шаг и условие закрытия |
|---|---|---|---|
| **P0** | **Политика записи и проверяемая причинность** — I01–I30; I28; I30-R01 | Отдельные writer-пути уже получили локальные learning/sleep/evaluation guards, но нет единого перечня всех владельцев записи и общего типизированного разрешения по фазам. Исправление одного call site не доказывает, что другой native writer не меняет веса, traces или внешнюю память. | Составить таблицу `writer → владелец → изменяемое состояние → допустимые фазы → receipt`; проверить все найденные writers в train, inference, evaluation, beam/VTE, sleep и restore. Закрывать только когда каждый writer имеет причинный тест: разрешённая фаза меняет только назначенное состояние, запрещённая — не меняет ничего долговременного/внешнего. |
| **P0** | **Транзакции, snapshot, checkpoint и идентичность объектов** — I24; I29-F02–F18; I30-R02/R03 | I29 исправил ряд конкретных rollback, identity и validator дефектов. Но полный object-graph recovery после частичного restore, атомарность загрузки всего организма, произвольные alias/view отношения, in-place consumption payload, смысл `use_fp16`, legacy migrations и сильная публикация low-level saver остаются отдельными задачами. Локальный rollback тензоров не восстанавливает частично изменённые Python-объекты. | Разбить работу на контракты: (a) staged/preflight load либо fail-closed loader; (b) fail-injection после каждого subsystem restore; (c) round-trip identity для общих контейнеров и tensor views; (d) явный формат/семантика FP16 и владение payload; (e) источник-версионные миграции и атомарная публикация. Приёмка — fingerprint и граф идентичности до/после, а после любой инъекции ошибки объект либо целиком старый, либо целиком новый. |
| **P0** | **Временная причинность, свежесть сигналов и владение событиями** — I06–I12; I24; I26; I28; I30-R04/R06/R08 | Одно конкретное расхождение token/theta clock исправлено в I30; I26 также исправил передачу текущего loss вместо stale `last_loss`. Остались физические, token, dwell, phase и event clocks с неодинаковыми владельцами; отложенный teaching может читать последний chemistry/context вместо состояния события, которое накопило eligibility. Фазу источника и время применения ряда регуляторных сигналов не всегда можно восстановить. | Ввести для событий компактную временную запись `event_id/source_tick/applied_tick/phase/owner`; проверить token event против дополнительных dwell ticks и длительных idle-интервалов. Закрытие — один и тот же causal event связывает вход, eligibility, модулятор, teaching и отчёт; старое/недоступное измерение никогда не маркируется текущим. |
| **P1** | **Нейронная физиология и E/I/SOC калибровка** — I01–I07; I09–I10; I13 | Исправлены некоторые reset, gating, noise/state и локальные contracts, но ряд решений намеренно не переводился в новые уравнения: причинный вклад PV и timing обратной связи, границы conductance, амплитудный смысл отдельных полей, SOC/MR provenance, локальные пороги и адаптация. Одна доля спайков или статическая телеметрия не доказывает селективный ответ на конкретный стимул. | На одинаковом состоянии сделать короткие impulse/stimulus-switch вмешательства по одному контуру; записать вход, проводимость, соматический порог, spike raster, L5 и downstream event. Отдельно проверить selectivity и recovery. Любой новый параметр вводить только после фиксации единиц/источника и измерения целевого эффекта; не принимать общий firing rate как единственное доказательство. |
| **P1** | **Химия: источник → динамика → рецептор → измеримый эффект** — I08–I09; I19; I22; I28; I30-R05 | I28 урегулировал владельца некоторых регуляторов и несколько фазовых гейтов; отдельные медиаторные пути уже наблюдаемы. Но tonic/phasic DA и связь с действием, D1/D2 композиция, ACh/5HT/NE/NO и локальные медиаторы, BDNF/H₂S consumers, геометрия объёмной передачи и концентрация→эффект не имеют полного общего временного/пространственного контракта. Запись концентрации в telemetry не считается действием на receiver. | Для каждого медиатора завершить строку контракта: источник, физический/событийный масштаб, локальный или глобальный scope, receiver, параметр receiver, ON/OFF причинная метрика. Начать с уже существующих путей и одной цели за раз; не подбирать коэффициенты и не подключать без владельца, единиц, парного контроля и отсутствия прямого химического голоса в token logits. |
| **P1** | **Локальная пластичность и распределение кредита** — I02–I04; I13; I23; I26; I30-R06/R09 | Исправлены отдельные правила PDSR-маски, реального displacement для SI и текущего loss/event gating. Не закрыты контракт batch identity для локальных следов, координаты NO/ветвей, delayed teaching state, происхождение reward и связь локального surrogate с полезным изменением ответа. Integrated `u_syn` расходуется по clock, но parity standalone/inference/evaluation/sleep ещё не измерена. | Сначала добавить per-event credit receipt: pre/post событие, transmission gate, eligibility, модулятор, реально применённый Δw и целевая ошибка до/после. Затем matched same-state ablation для одного writer. Условие закрытия — измеримый и воспроизводимый эффект на held-out target при включённом writer и отсутствие эффекта при его выключении; один факт изменения веса недостаточен. |
| **P1** | **Эпизодическая память, адресация и происхождение** — I04; I12; I17–I19; I29-F12/F15/F16; I30-R03/R11 | Часть DG/CA3, полюсов, replay и DHT wiring исправлена. Однако устойчивые IDs при pruning/restore и между CA3/DHT/episode buffer, DHT payload до потребителя, Pool C provenance, роли с confidence/domain, корреляция памяти с фактическим ответом и cursor/tokenizer ownership не закрыты. Автоматически связывать либо удалять записи опасно, когда один DHT slot может содержать не только episode-связь. | Утвердить версионируемые IDs и manifest источника; добавить проверяемое remap для pruning/restore; протрассировать один эпизод от записи до cue/mesh и декодированного токена. Отдельно проверить retrieval на знакомых, переформулированных и конфликтующих эпизодах. Запись в память, retrieval score и выбор ответа — три разные метрики. |
| **P1** | **Mesh/readout и надёжность источников** — I13–I14; I21; I23; I30-R07/R08 | Совместный query path train/generation частично выровнен, а SWR cue имеет pre-mesh путь. Всё ещё не доказана task-информация при сжатии представлений, калибровка надёжности readout/TDR/episodic/CA3, вклад SWR в mesh score/ответ, абсолютная позиционная адресация apical cue и добавочная польза `w_ba44_bridge` без дублирования symbolic/frame context. Entropy/концентрация кандидатов не равны вероятности правильности. | На фиксированных prompt+runtime state записать по каждому источнику raw scores, shortlist, cue до Mesh, Mesh pattern/event и decoder target rank/NLL. Сделать парные on/off вмешательства, обучать calibrator только на fit prompt families и оценивать на held-out families без target leakage. Источник получает gate/amplitude только если это улучшает held-out ΔNLL/rank; logits и vocabulary остаются у единого decoder. |
| **P1** | **Генерация, ветви и end-to-end отказ** — I22; I24–I25; I30-R10/R13 | Исправлена часть branch evidence/continuation и тестов, но финальный выбранный токен ещё не всегда проходит reafferent шаг; beam state не атомарен со всеми sleep/homeostasis writers; continuation/EOS prefix contract и некоторые публичные kwargs остаются неоднозначными; `language_conflict` не измеряет конфликт независимых источников; grounding преимущественно диагностический. Action commitment пока не равен фактическому выполнению и наблюдённому outcome. | Создать один trace receipt от запроса до финального текста: query → memory sources → branch/token → mesh event → decoder token → commit → reafference → finish reason/grounding. Проверить known/rephrase/unknown и несколько реальных ответов; классифицировать отказ на первом неверном этапе. EOS — один из показателей траектории, а не самостоятельный критерий полезности. Для beam отдельно доказать изоляцию и корректное восстановление каждой ветви. |
| **P1** | **Сон и перенос знаний в долговременную кору** — I04; I07–I12; I17–I18; I26–I28; I30-R12 | SWS/REM и отдельные state/wiring-контракты проверялись, но не выполнено matched сравнение сна с бодрствованием при равной цене, не измерено удержание A после обучения B и полезность генерации после сна. `interleaved_pairs`, replay coverage и перенос в конкретные активные cortical weights должны относиться к тем же эпизодам и измеримым получателям, иначе вызванная консолидация не доказывает функциональный перенос. | После закрытия temporal receipts провести ограниченный A→SWS/REM→B→SWS/REM эксперимент и сопоставимый бодрствующий контроль на одной архитектуре и одинаковом количестве входных событий. Логировать fresh/old IDs, replay pairs, реально изменённые веса/связи и held-out ответы по A и B. Приёмка — сохранение A и усвоение B лучше matched control без регрессии генерации. |
| **P2** | **Мировые знания, персональная память и truth provenance** — I17–I19; I25; I30-R11 | Есть проверки отсутствующих/конфликтующих/superseded рёбер и более консервативный текстовый grounding, но нет независимого truth oracle. Одна identity-векторная запись не покрывает типизированные факты о пользователе; clause splitting/лимит полюсов могут терять отношения; ontology role map лишён confidence/alternatives/domain. Dreamer пока проверяет соответствие зарегистрированных графов, а не перенос на новую семью; `truth_verified_externally=False` остаётся честным статусом. | Определить typed evidence: субъект, отношение, значение, условие, источник, время, домен, confidence и конфликт/замена; выбрать user/session ownership policy. Построить held-out композиционные запросы с несколькими clauses и unseen graph families. Без внешнего источника сохранять маркировку «не проверено извне», не повышать повторяемость симуляции до факта о мире. |
| **P2** | **Действия и обучение по последствиям** — I22; I30-R13 | Внутренние предложения и action IDs ещё не образуют полный цикл; обычный chat не имеет доверенного receipt о том, что действие выполнено и каков результат. Награждать commitment как outcome означало бы обучать на неподтверждённом событии. | Сначала определить внешний outcome receipt с issuer/action ID и защитой от повторного применения; связать выбранное действие с фактическим результатом, sleep/metabolic context и отдельным reward trace. Затем провести reversal-контроль на небольшой задаче; до этого не подключать искусственную награду к DA/пластичности. |
| **P2** | **Полезность обучения и интегральная acceptance** — I01–I30; особенно I03/I13/I17–I18/I21–I28; I30-R14 | Большинство последних итераций проверяли адресные контракты, а не обученный организм. Полный pytest и acceptance на актуальном checkpoint не проходили; checkpoint после архитектурных изменений может быть нерепрезентативным. Изменение веса, firing telemetry или прохождение unit suite отдельно не доказывают полезную генерацию. | После P0/P1 собрать малую воспроизводимую оценку на согласованной архитектуре: свежий train, held-out prompt families, same-state source ablations, свободная генерация и отдельный контроль после сна. Сохранять traces и state fingerprint. Сравнивать полезность ответа, factual/source grounding, rank/NLL, спайковую селективность и retention раздельно; только затем увеличивать обучение/число seed. |
| **P2** | **Тестовый долг, профилирование и масштабирующая стоимость** — I02; I05; I11; I13; I21–I24; I30 | Несколько исторических интеграционных запусков сохраняют отказы из-за старого API, пустой decoder vocabulary или устаревших ожиданий; их нельзя считать ни зелёными, ни автоматически дефектом production. Счётчики FLOPs и event telemetry не заменяют измерение wall time, allocation и памяти. Полный pytest не был критерием этих помодульных срезов. | Классифицировать каждый оставшийся integration failure как актуальный contract / stale test / production bug и зафиксировать основание. После причинной приемки выполнить базовый полный regression suite через `limited_run.py`; отдельно профилировать dense/indexed/PDSR и beam allocation на одной задаче. Не смешивать исправление теста с заявлением о качестве или ускорении. |

### Что не следует возвращать в backlog как незакрытое

* В I26 исправлены конкретные stale-loss и eventless teacher-forcing score пути; это не доказывает эффективность upstream local credit.
* В I28 исправлены несколько владельцев `met_gain`, admission гейты и lifecycle-факты сна; это не доказывает перенос знаний после сна.
* В I29 исправлены выбранные evaluation rollback, общая role-dictionary identity, вложенная readout validation, language vocabulary contract и save-during-evaluation; это не означает атомарность всей загрузки/всего Python object graph.
* В I30 исправлено продвижение hippocampal theta на границе token event, а не на каждом физическом dwell tick. Адресный тест прошёл **10 проверок**; это не закрывает остальные временные контракты.
* Все численные результаты предыдущих тестов остаются локальной регрессией соответствующего среза. Они не являются доказательством обучения, полезной генерации, checkpoint quality или полного системного acceptance.

### Рекомендуемый порядок работ

1. **P0: исключить скрытые записи и повреждение состояния** — writer registry, evaluation/mode permissions, staged restore и failure injection.
2. **P0: замкнуть временные receipts** — единое происхождение событий и модуляторных/learning-сигналов по clock domain.
3. **P1: доказать причинный путь одного сигнала за раз** — local credit, chemistry, memory, spiking, Mesh/readout; same-state on/off и конкретный downstream target.
4. **P1: сквозная генерация и сон** — trace первого отказа, затем matched held-out проверка ответа и retention.
5. **P2: обучение, acceptance и оптимизация стоимости** — только после фиксации архитектурных контрактов; сначала малый воспроизводимый pilot, затем расширение.

Полный pytest, обучение, загрузка checkpoint и длительный sweep для создания этого реестра не запускались: документ консолидирует уже сохранённые результаты и ограничения I01–I30.

## 142. P0 writer audit — защита synapse topology/baseline в evaluation

**Область среза:** `USSynapse` как владелец долговременных весов, структурного состояния и epoch-baseline. Это первый локальный фрагмент реестра I31, а не утверждение о полном покрытии writers организма.

### Карта проверенных writers

| API / состояние | Где стоит защита | Результат аудита |
|---|---|---|
| `learn()` → fast/slow weights, tags, eligibility и локальные traces | `learning_enabled` и вызывающий `learn=`; evaluation рекурсивно закрывает `learning_enabled` | Существующий контракт; не переоткрывался этим срезом. |
| `homeostatic_scale()` → `w_slow` | Прямая проверка `learning_enabled` внутри метода плюс `allow_weight_updates` у `HomeostaticController.regulate()` | Проверено существующей регрессией: прямой вызов в evaluation сообщает `blocked_learning_disabled`. |
| `structural_plasticity()`, `consolidate*()`, `promote_*()` → топология/веса/scaffold | Внутренний `learning_enabled` и/или evaluation patch plan по имени метода | Оставлено как существующий путь; полный список callers ещё требует общей сверки. |
| `pin_top_block_sparse_lanes()` → `pinned_block_mask` и `scaffold_state` | До этой правки не попадал под `_EVALUATION_MUTATORS` и не имел `learn=` | **Найден незакрытый writer.** Evaluation могла менять topology/scaffold до итогового rollback. Добавлен в явный список запрещённых evaluation mutators. |
| `capture_epoch0_snapshot()` → `w_epoch0_snapshot` | До этой правки не попадал под `_EVALUATION_MUTATORS` и не имел `learn=` | **Найден незакрытый writer.** Baseline мог фиксироваться из промежуточного состояния evaluation. Добавлен в список mutators. |
| `trigger_chabc_event()` → `scaffold_state`, `pnn_maturity`, `chabc_window_ticks` | До этой правки не попадал под `_EVALUATION_MUTATORS` и не имел `learn=` | **Найден незакрытый writer.** Окно пластичности могло открываться внутри evaluation. Добавлен в список mutators. |
| `ConversationalDialogueState.record_observed_turn()` → наблюдённая история, счётчики и pole vectors | Единственный production call site проверял `_evaluation_depth`, но сам публичный writer не защищался при прямом вызове | Добавлен в evaluation mutators. Это закрывает обход call-site guard внутри evaluation organism. |
| `SourceGroundingAuthority.add_record()` → asserted/verified records и quarantine | Ingestion API проверял evaluation depth, но прямой вызов authority мог писать в доказательную память обходным путём | Метод теперь сам отказывает при активном `_evaluation_depth`, до создания записи и поиска конфликтов. Ошибка явная, без тихого пропуска. |
| `advance_time()` → `u_syn` и физиологические traces; decay weights только при разрешённом learning | Clock-владелец; weight-decay путь проверяет `learning_enabled` | Runtime-физиология может двигаться во время rollout, затем восстанавливается транзакцией evaluation. Это отдельно от долговременной записи. Межфазная parity ещё не принята. |

В `ziwago/organism/flat.py` `_EVALUATION_MUTATORS` расширен четырьмя именами API. Для authority добавлена локальная проверка владельца evaluation в `ziwago/organism/verified.py`. Это использует действующую фазовую границу, не вводит второй флаг обучения и не меняет нормальное обучение/сон.

### Проверка

Добавлены регрессии в `tests/test_v29_transaction_identity_regressions.py`: новые writers вызываются внутри evaluation и проверяется состояние **до выхода** из контекста; `SourceGroundingAuthority` проверяется отдельно на отказ до записи. Повторный запуск файла транзакционных регрессий плюс существующий homeostatic evaluation guard через `tools/limited_run.py`: **12 passed за 5.18 с**, пик **2.16 ГБ**, Job Object cap **4.47 ГБ** (`logs/i31_eval_writer_registry_suite2.log`). `py_compile` и `git diff --check` прошли.

### Граница и продолжение P0

Этот результат закрывает только три обнаруженных `USSynapse` evaluation entry points. Он не подтверждает полноту writer inventory по кортикальной homeostasis, химии, hippocampus/DHT, world graph, action receipts, tokenizer/corpus cursors и restore APIs. Следующая часть аудита должна перечислить для этих владельцев состояние и действующий guard, затем проверить только конкретные пути без владельца/фазового допуска. Изменения checkpoint загрузчика и обучающих уравнений в этом срезе не выполнялись.

## 143. P0 runtime restore — preflight и rollback commit

**Область среза:** проверка snapshot до первой записи и rollback `load_runtime_state()` при исключении во время commit. Это закрывает транзакцию runtime-state restore на уровне проверенных владельцев, не утверждая атомарность всех последующих checkpoint migrations/overlays.

### Изменения

| Участок | Изменение | Причинный эффект |
|---|---|---|
| `ziwago/cortex/moe_cortex.py::validate_runtime_tree_data()` | Добавлена безмутационная проверка закодированного дерева: class tags, object IDs/references, generator, sequence/deque, path/slice и torch type markers. | Ошибочный runtime object tag и неразрешимая ссылка выявляются до `load_runtime_tree()` и копирования тензоров в существующие объекты. |
| `ziwago/organism/flat.py::_validate_runtime_rng_state()` | Python, CPU/CUDA Torch и NumPy RNG проверяются временными генераторами. | Некорректное позднее RNG-поле не оставляет уже восстановленные поля организма и не меняет process-global RNG. |
| `ZiwagoPureSynapticDialogueOrganismV14.load_runtime_state()` | До мутации проверяются верхняя схема runtime, структура core/MoE/SLL, cortical version, encoded trees, SLL state и доступный cursor validator. Инвалидация `external_scco_epoch` перенесена за preflight. | Проверенные ошибки формата отвергаются до первого изменения live owner. |
| `load_runtime_state()` before-image | Снимается runtime snapshot через `reuse_tensors=True`: небольшие значения клонируются, крупные alias-тензоры потоково записываются чанками в временный файл. При commit-ошибке large tensor owners восстанавливаются с диска, затем повторно применяется snapshot для core/MoE/SLL, RNG, BPE cache и streamer cursor. | Сбой после частичного commit возвращает fingerprint состояния и сохраняет identity повторно используемого большого tensor owner без второй полной копии его данных в RAM. |
| Ошибка самого rollback | Если повторное восстановление не проходит, выставляется `_runtime_restore_failed`, а дисковый before-image остаётся по `_runtime_restore_rollback_artifact`. | Ошибка не маскируется; остаётся путь к исходным байтам для диагностики/ручного восстановления. |
| `load_self_contained_checkpoint()` | `loaded_checkpoint_path` назначается только после runtime restore, migration и checkpoint overlay. | Неуспешная предварительная проверка не объявляет кандидат активным checkpoint. |

### Проверка

Добавлены fault-injection регрессии в `tests/test_v29_transaction_identity_regressions.py`: invalid NumPy RNG/object tag не меняют live owner; неуспешный checkpoint preflight сохраняет предыдущий `loaded_checkpoint_path`; ошибка после применения cortical state восстанавливает fingerprint всего tiny runtime, исходные байты/identity 1 MiB tensor и `external_scco_epoch`; ошибка повторного restore оставляет before-image на диске. Финальный набор `tests/test_v29_transaction_identity_regressions.py` + `tests/test_organism_load.py` через `tools/limited_run.py`: **18 passed за 5.50 с**, пик **2.15 ГБ** при лимите **4.55 ГБ** (`logs/i33_runtime_restore_transaction_suite.log`). Таргетированный прогон прошёл: **2 passed за 3.38 с**, пик **1.57 ГБ** (`logs/i33_runtime_restore_transaction_targeted.log`; в том же файле лога оставлена и первая неуспешная попытка до исправления refactor NameError). `py_compile` и `git diff --check` прошли.

### Граница

Транзакция охватывает `load_runtime_state()`. Шаги `apply_restore_migrations()` и `readout.apply_checkpoint_overlay()` в `load_self_contained_checkpoint()` выполняются после него и пока не входят в общий rollback: позднее исключение там может оставить уже восстановленное runtime с частично применённым overlay. Перед-image для крупного состояния создаёт дисковую запись размером до суммы всех alias-тензоров ≥1 MiB; её длительность и объём для полного организма не измерялись. Также не загружался большой/старый checkpoint, не запускались обучение и генерация.

