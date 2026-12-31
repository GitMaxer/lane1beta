# SYNARCH — Wave15C: стык знания и физиологического чтения

**Исследовательская ветка multidimensional.** База `628fcd3629fce8ec6c88250eb436b047b6cee8fd` (Wave15B). Native runtime, trainer, main, режимы по умолчанию не изменены. Runtime source SHA256: `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71` (233 файла). Все BPE assets закреплены. Никаких GPU/TPU или долгого обучения в этом часовом цикле.

## A. Структура знания действительно помогает определить роль, но это не универсальный парсер

**Concordance gate** между локальной inferred scope и независимо наблюдаемым source context. Внутренний кандидат не может самостоятельно выписать себе наблюдаемую квитанцию. При несовпадении источника, view, model pin, либо области — отказ, и role blocks не выдаются.

3 actual Flat seeds 9991/10007/10009, 296 независимых BPE имён на seed:
- Direct latent orientation: 24/36 правильных, 11 ошибок, 1 отказ.
- Scope concordance: 24/36 правильных, 9 ошибок, 3 отказа.
- Принудительно неправильный внешний scope: 6/36 допусков у direct, 0/36 у concordance.
- Сложные неизвестные: 12/18 допусков у direct, 0/18 у concordance.

Сама scope — ещё не роль. Поэтому отдельно разработали **RoleFrameChart**, обучаемый локальный ordered-frame chart. Независимые source/role fit группы, отдельная калибровка абсолютной ориентации; frame допускается только при согласованности, неизвестность/противоречие калибровки его закрывают. В прочитанной 64D локальной геометрии, а не в BPE ID, узнаётся квалифицированный frame; передаётся candidate-only 4×64 role-block без target ID. Source receipt по-прежнему должен быть независимо наблюдаемым.

Новый matched panel: actual Flat seeds 10037/10039/10061; контрольная latent bank и новый chart на тех же held источниках.
- Latent direct 24/36 правильных, 10 ошибочных, 2 отказа.
- Scope-gated 24/36, 9 ошибочных, 3 отказа.
- **Typed role chart 33/36 правильных, 0 ошибочных, 3 отказа**; все 33 корректных выходных role blocks exact против independently authored orientation control.
- Consensus двух механизмов: 24/36, 0 ошибочных, 12 отказов.
- Принудительно неверная область 0/36 и hard unknown 0/18 у chart/consensus; direct 6/36 и 12/18 допуска. Повтор роли exact после hardening source bridge. RoleFrameOwner сохраняет реальные fit/cal наблюдения и при restore заново квалифицирует chart; rehashed flip роли отклоняется. Все исходные model/role pins и результат совпали на тех же трёх native seeds; добавлен отдельный envelope pin; 438–441 KB полного proof snapshot. Это цена хранения исходных наблюдений для повторной независимой квалификации.

Ограничение: held имена независимые, но **знакомые предикатные frame families**. Scope из Wave15B всё ещё отказывает неизвестным настоящим семантическим конструкциям. Не выдаём классификацию источника за способность автоматически понять незнакомую речь. Не утверждаем абсолютную правильность синтаксиса вне этих панелей.

## B. Экономия повторного обслуживания

Immutable ScopeKnowledge и qualified RoleFrameChart кэшируют строго канонический blob/digest при создании поколения, но restore по-прежнему полностью валидирует journal. Три реальные native input memory fixtures seeds10067/10069/10079, 116 независимых имён на seed, 100 повторов, каждый cached и пересериализованный blob и SHA побайтно равны: медиана serialize+pin 14.48–15.38 ms → cached 1.49–1.65 μs. Это время получения уже рассчитанной квитанции, не время обучения или полного query. Стоимость — удержание сериализованного 275–276 KB снимка дополнительно к модели, не экономия RSS.

## C. Действительно физический native experiment (CPU 2×128, не обучение)

Параллельное развитие интерфейса чтения, не внедрение в физиологию. Вход — тот же реальный BPE sensory query. В HKB сначала независимо засвидетельствованное состояние A, затем ревизия двух источников B. Фактический и distributed read совпадают; тот же фиксированный 64D гипервекторный readout связывает facet simplex/ordinal геометрию со входом. Один и тот же native owner перед каждым arm восстанавливается побайтно, RNG совпадает, обучение выключено, нет decoder target ID. 
- Stock: вход одинаков при перемене M; sham: ортогонально перемешанная копия гипервекторного сигнала при той же энергии и угле относительно исходного BPE input. Это контроль неспецифической чувствительности, не «другая физиология».
- Initial three fresh seeds 9951/9967/9973: **864 физических тика**, все initial/restoration pins exact. Bound0.35 меняет 6/18 парных spike trajectories, sham меняет 9/18. Held простой независимый centroid diagnostic на accumulating spikes: stock 0/18 (18 отказов); bound 6/18 правильных, 6 неправильных, 6 отказов; sham 8/18, 4 неправильных, 6 отказов. **Нет выигрыша от bound на этой силе**.
- Fresh full-path two-seed control 9977/9983: **656 физических тиков**. Первая проверка 256/512D parity и revoke→missing→exact stock physical response для обеих seed, весь owner восстановлен. Два gains, одинаковая энергия; 8 held решений на arm. 
  - 0.35 bound: router8/8, gate5/8, spikes4/8, Mesh4/8; sham: 6/8, 6/8, 2/8 (4 отказа), Mesh5/8. 
  - 0.75 bound: router8/8, gate7/8, spikes6/8, **Mesh8/8**, L5 6/8; sham: 8/8,5/8,5/8, **Mesh5/8**, L5 5/8.
  - Stock: все 8 held запросов каждой стадии неразличимы/отказаны, и идентичная реакция в A/B. Таким образом влияние M на физическую динамику в этой контролируемой схеме реально, но сила связи важна и сильный readout substantially меняет направление вектора. Нельзя считать, что данный gain «правильный» либо восстанавливает смысл или speech.

- После exploratory 0.75 **наперед выбранное независимое повторение** на трёх новых Flat seeds 10081/10091/10093, новые четыре BPE cue templates: ещё 600 физических тиков. Gain 0.75 фиксирован до этого повтора. На held: Mesh bound **9/12**, sham **9/12**, spikes bound 8/12 (2 ошибки, 2 отказа), sham 9/12 (3 ошибки), gate 10/12 vs 11/12; router 12/12 обеими. Все калибровочные размеры 256/512 и revoke→stock exact. **Специфический выигрыш сильного bound над matched sham не воспроизвёлся.** Не продвигаем ни этот binding, ни gain как рабочую физиологическую политику. Вместе 8 независимых малых native владельцев и **2120 физических тиков**; доказана причинная доступность изменяемого M для динамики, а не научившееся смысловое чтение.

## D. Верификация

6/6 named detached tests Wave15C; 38/38 Wave15B повторно после кэша. Wave15B historical 688/688,239/239,39/39. Native input experiments explicitly clocks 0; физические перехваты только на disposable owner с exact same-owner restore. Никаких изменений production runtime, никакой тренировки, никакой оценки генерации. Измеряется обратимость источникового знания и доступность его геометрического сигнала на физическом пути, не полноценное обучение нейронов.

**Следующий инженерный этап:** добиться полезной, метаболически дозированной связи между 64D типизированным входом и HKB знанием, проверить её относительно равносильного sham на многозначных и новых связях. Только потом квалифицировать нейронный readout, связи с MESH/SDR и полное свободное поколение. Параллельно расширять predicate/semantic context не заучиванием BPE, а независимыми источниками и локально обучаемыми отношениями. Не выдавать уменьшение числа отказов за качество, если растут ложные допуски.

## E. Воспроизведение

Из корня репозитория (Python 3.12, NumPy 2.3.5, Torch 2.9.1 CPU, GPT-2 assets с проверяемыми SHA):
- `python experiments/knowledge_core_unification/global_merge/wave15c_smoke.py`
- `python -m experiments.knowledge_core_unification.global_merge.role_frame_chart_probe --assets <asset-root> --out roles.json`
- `python -m experiments.knowledge_core_unification.global_merge.scope_cache_benchmark --assets <asset-root> --out cache.json`
- `PYTHONPATH=. python experiments/knowledge_core_unification/global_merge/native_memory_response.py --assets <asset-root> --out physical_initial.json`
- `PYTHONPATH=. python experiments/knowledge_core_unification/global_merge/native_memory_path.py --assets <asset-root> --out physical_path.json`
- `PYTHONPATH=. python experiments/knowledge_core_unification/global_merge/native_memory_path.py --assets <asset-root> --out physical_replication.json --replication`

**SYNARCH**
