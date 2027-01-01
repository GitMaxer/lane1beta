# BLUE — Contact Capacity, Causal Contrast Plasticity & Temporal Geometry

Base `multidimensional=8325e886c05e8b71e3806da6f34b66c3790f7a7e` (AGN-1), Blue parent `ef18be8874e7f0336888269e4177237f4d139250`. Точный 260-файловый runtime tree `429759d639e5603579de767423b84b013635c527`, проверен по [предыдущим source pins](../blue_phase_safe_working_point/RUNTIME_PINS.json); upstream ContactProjector blob `ee3e4e5fc26867eafb681158ae33e5f5622e2745`. Никаких изменений default, main, multidimensional, HKB, GOA, SLL или чужого receiver; только исследовательская ветка Blue. CPU; CUDA не использовался. Ask to Test #22 — 91 комментарий, без нового запроса.

## 1. Фундаментальная граница текущего дендритного пути

Нативный `DendriticTree.mask[D]` распределяет 64 физических контакта по семи непересекающимся ветвям. AGN `ContactProjector` превращает 7×64 логических значений в 64 контакта. При всех активных ветвях, полном бюджете, фиксированном chart и gate, до pruning это линейная карта P: R448→R64. В 8 фактических масках rank(P)=64, null dim=384; распределение ёмкости неравномерно, в проверенных масках 3–16 контактов на ветвь. После проекции внутри дерева находится дополнительная карта:

```
raw_branch_in = x_in @ (w_syn * branch_mask).T  # [B,7]
n_branch_in = tanh(raw_branch_in) @ w_branch_cascade.T
v = n_branch_in.unsqueeze(1).expand(-1, n_neurons, -1)
```

Это общий семимерный сигнал, развернутый на всё множество клеток, а не семь независимых 64D входов на каждый нейрон. `alpha`, `w_apical_gate`, prior state, cascade и апикальный контекст меняют последующую динамику, но при фиксированных W/контексте не могут восстановить точно потерянное содержание текущего входа. На проверенных масках rank(WP)=7, null dim=441. Это ранг **данного AGN correction/dendritic path**, не всего организма: независимые FF/CA3 пути, history и химия имеют другую информацию. Ранг непрерывной геометрии не эквивалентен числу различимых конечных фактов/классов. Много дискретных кодов может быть различимо и в 7D. Dynamic gating/budget нелинейны, ранг полной карты не заявляется вне фиксированного режима.

56/56 конструктивных пар различных 448D логических кодов попадают в **одинаковые FP32 контакты** при одинаковом source norm/дозе. Actual DendriticTree дал побитово одинаковое branch voltage и g_tree. Ещё 56/56 пар разных 64D контактов (две противоположные контактные комбинации одинаковой нормы, выбранные только по нативному W) имеют побитово одинаковый weighted 7D projection и actual branch voltage/activity/g_tree/plateau. 224 отдельных isolated tree sample calls. Независимая live-trace проверка в разделе 2 подтверждает exact pre-cascade equality на всём 8-tick window вплоть до emitted spikes/MESH. Для истинной collision на контактах local learner, видящий лишь эту доставку и одинаковый runtime, не может восстановить классы; если различие потеряно только в W, изменение W может выбрать иную row-space, но не увеличивает мгновенный ранг.

### Временное разнообразие как математический выход, а не доказанная физическая память

Actual AGN balanced charts с независимым seed на каждый такт, прежняя физическая маска. Повторение одной карты не даёт нового rank. Ранг конкатенированного contact stream ограничен Σ_b min(64,T m_b); после фиксированного W — min(448,7T). Независимые карты на T тактов требуют явного сохранения независимых измерений (clocked state/temporal readout); расчёт не утверждает, что сам орган их сохраняет.

| T | rank контактов, balanced (min–max 8 seed) | rank после W | повтор одной карты |
|---:|---:|---:|---:|
|1|64|7|64 / 7|
|2|128|14|64 / 7|
|4|256|28|64 / 7|
|7|380–429|49|64 / 7|
|8|400–448|56|64 / 7|
|16|432–448|112|64 / 7|
|32|448|224|64 / 7|
|64|448|448|64 / 7|

Для произвольного 448D сигнала полное линейное восстановление через 7D projection требует **не менее 64** независимых волн на данной структуре. Не значит, что естественному знанию нужно 64 прохода: низкоразмерная содержательная подструктура может потребовать гораздо меньше. Для fixed chart даже изменяемая W без пересъёма chart ограничена исходными 64. Численные ранг/conditioning сохранены в receipts; near-singularity и шум могут сделать фактическое восстановление хуже. На 56 конструктивно collided binary факторов ×12 независимых held contexts matched sparse 7 contacts/frame, одинаковая норма каждой активной ветви (detached normalization только для контроля), обычное повторение 672/1344 (0/672 полных opposing pairs). Две независимые карты: 1308/1344, 636/672 opposing pairs. Четыре: 1344/1344 и 672/672 даже на weighted branch summaries в detached classifier. Dense control 64 контакта/такт сильнее в одном чтении, **не** равнобюджетен sparse. Это специально созданные adversarial first-chart collision пары; не общая оценка естественных знаний. Предсказатель читает сохранённые отдельные измерения, а не actual MESH.

Реальная физическая проверка temporal diversity на 4 новых component seeds 15941/43/47/53, 56 role pairs across 2 amplitudes (.1, 1), 8 тиков. Same first wave, каждый такт ровно 7 контактов и одинаковая L2² внутри пары; в обоих timing variants (`rotating`/reverse remaining same charts) **56/56** пар различаются после 7D projection, branch voltage и g_tree. Но 0/56 различимых emitted spike/MESH pairs, как и repeat. Все arms eventful (не тишина), по 3584 событий на 28 пар/tone/arm и 0 plateaus. 2688 actual component sample-ticks. Необходимо довести контраст до события без глобального усиления; не добавлять автоматические проходы на основании только разницы напряжений.

## 2. Независимая прямая проверка AGD на реально доставляемых контактах

Полный [native component report](native/REPORT_RU.md), код и агрегаты. Реальные AGNEncoder→actual ContactProjector→AGDConductance→DendriticTree→USNeuronPool→MESH; 2 fresh seed 16601/16603, 96 train source combinations, 96 independent FIT, 48 held combinations/seed. 8 тиков, frozen baseline, shuffled learned multipliers, pooled matched correction. 14 624 component sample-ticks, 3168 actual calls per component; 1536/1536 local updates реально приняты, frozen no change. 288/288 FIT+HELD measured contact doses matched abs1e−6; max spread 1.92e−8, не побитовое равенство. Stock no correction не является equal-dose. 

Held role swaps 48/48 различимы в actual 7D raw projection и margin у всех ненулевых correction arms; но 0/48 по spike identity/MESH. Role-content diagnostic by FIT-only centroids: contacts stock/flat/frozen/learned/shuffle 73/82/84/84/85 из288; projection 85/82/80/80/80; spikes/MESH 24/288 во всех. Endogenous residual почти не изменился. AGD learned не превзошла frozen/shuffled по содержательной структуре; текущий механизм **NO-GO** для semantic promotion. Точные physically different contact null pairs, найденные независимо на двух seed, имеют 8/8 побитово одинаковые live traced raw projections, branch, drive, margin, spikes и MESH. Не утверждаем, что такое совпадение есть у всех реальных текстов или 64D входов. Receiver пока не квалифицирован; нативная генерация/EOS не проверялась.

## 3. Новый кандидат — content-contrast local orientation (CCLO)

Цель: отличить качество содержательного измерения от качества аналогового восстановления. В контролируемых источниках одна заданная **relation factor** мала по амплитуде, nuisance context существенно сильнее. То, какая пара наблюдений соответствует изменению отношения при общем контексте, известно из source evidence; сам знак класса рандомизирован при обучении и **не передан** пластичности. В каждом физическом branch контактный подпространственный вектор w нормирован, `C=E[(x_a−x_b)(x_a−x_b)^T]` на source-paired observations, `N=E[mid mid^T]+εI` для помех. Локальный градиент Rayleigh ratio `C/N` на касательной к w, ограниченный поворот на .35 rad. Аналоговый контроль использует градиент общей контактной covariance (rank-one analog reconstruction), shuffled нарушает correspondence источников, random направление; одинаковая физическая support, row norm и L2 изменения в FP64 (проверено; tree материализует FP32). Контрастный кандидат не увеличивает 7D мгновенный ранг и не может «отменить» exact 64D collision. Это экспериментальная локальная ориентация w_syn в отдельном DendriticTree, не штатная AGD, не внедрение в Flat. Class labels используются только для FIT evaluation centroids и held accuracy, не для fit W и не при чтении.

2 независимые камеры ×8 новых component seeds (15961…16001, 16007…16061), 7 native branches, source-context FIT/CAL/HELD disjoint (80/32/80 paired contexts each). Условия одинаковы; фиксированная .35, без выбора по HELD. На 16/16 seed CCLO лучше stock, analog, shuffled и random по held classification и отдельно увеличивает actual dendritic voltage gap. 

| Local orientation | Held correct /17920 | Both held pairs /8960 | Analog reconstruction NMSE (ниже лучше) | Actual branch gap, mV |
|---|---:|---:|---:|---:|
|stock|10230|1300|.88369|.46619|
|analog|9806|864|.75991|.46114|
|shuffled|9828|887|.76288|.48593|
|random|10205|1271|.87551|.47636|
|**CCLO**|**11959**|**2999**|.90354|**.91136**|

Именно нужная причинная декомпозиция: улучшение конкретной наблюдаемой relation-factor классификации (+9.65 п.п. против stock, +12.01 п.п. против analog), **при ухудшении** общей аналоговой реконструкции. Контроль analog уменьшает NMSE, но теряет целевую структуру. Pair correctness 2999 vs1300. Actual tree контроль проявляет различие в D1–D7 (изолированные single-step 89 600 sample exposures across arms; не USNeuronPool/MESH, не Flat). 16/16 independent victories vs each control в этой конструкции, не подтверждение знания из естественного языка. Синтетические relation/nuisance законы нарочно известны и разделены; нужно подтвердить реальными авторизованными источниками, где эта геометрия может быть сложнее. Не распространять эффект на AGD без реальной интеграции и отдельного теста. 

### Удержание ранее освоенного контраста при новом

Detached последовательный A→B на 8 других seed, 56 branches. Сначала CCLO старого отношения, потом новая локальная ориентация с равным углом/нормой. Protected variant сохраняет компонент w вдоль top eigenvector старого observed contrast covariance, вращает ортогональный остаток на угол, точно сохраняющий L2 дозу; 56/56 feasible, max old projection drift1.53e−16. Old evaluation centroids заморожены до обучения B. Из 6146 первоначально правильных old examples: structural сохранил 5442, protected5488 (+46); новый outcome 6487/8960 и6370/8960 (−117); frozen old6146, new5544. Математическая защита одной оси не гарантирует удержание всех ответов, поскольку nuisance responses и новые контексты меняются. Полная old acquisition/retention нативная не доказана. Открытая задача — расширить guard на действительно приобретённую геометрию, не уничтожая свободные направления и не принимать аналоговый residual за цель.

## Рекомендация

Приоритет Blue: CCLO как opt-in experimental механизм, связанный с реальными **source-authorized** contrasting observations. Сначала при frozen W локализовать, какие признаки доходят в raw 7D; затем сравнить bounded content-oriented orientation и штатную AGD с equal realized dose/weight change, старое знание и source-disjoint paired-held. Требовать устойчивого выигрыша в actual spike identities, MESH и свободном продолжении, а не в аналоговых расстояниях. Избирательная temporal chart diversity возможна при малом числе волн, когда доступна только нужная низкоразмерная информация; не считать 64-волновое полное восстановление практичным и не создавать второй decoder. Никакого default activation до стабильно обученного receiver. NKB/AGN текущие исходники не менять.

## Воспроизведение

```bash
P=experiments/knowledge_core_unification
Q=$P/blue_contact_capacity
export PYTHONPATH="$PWD:$PWD/$Q/limit"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s "$Q/limit" -p 'test_*.py' -v
python "$Q/limit/limit.py" --output /tmp/contact-rank.json
python "$Q/limit/temporal_physics.py" --output /tmp/contact-temporal.json
python "$Q/limit/contrast_learning.py" --output /tmp/contact-learning.json
python "$Q/limit/contrast_learning.py" --seeds 16007 16009 16013 16021 16033 16037 16057 16061 --output /tmp/contact-confirm.json
python "$Q/limit/retention.py" --output /tmp/contact-retention.json
python "$Q/limit/verify_limit.py" "$Q/limit" --output /tmp/contact-summary.json
cmp /tmp/contact-summary.json "$Q/limit/METRICS.json"
# Agent independent native component script retains its original exact imports:
WORK=$(mktemp -d)
mkdir -p "$WORK/blue_contact_native/upstream"
cp "$P/adaptive_geometric_neurodynamics/"*.py "$WORK/blue_contact_native/upstream/"
export PYTHONPATH="$PWD:$WORK:$PWD/$Q/native"
python -m unittest discover -s "$Q/native" -p 'test_native_contact.py' -v
for seed in 16601 16603; do python "$Q/native/native_contact.py" --seed "$seed" --output "$WORK/$seed.json"; done
python "$Q/native/verify_contact.py" "$Q/native/16601.json" "$Q/native/16603.json" --output /tmp/native-contact-summary.json
cmp /tmp/native-contact-summary.json "$Q/native/METRICS.json"
(cd "$Q" && sha256sum -c PUBLICATION_SHA256SUMS)
```

Total 11/11 focused regressions (7 limit, 4 AGD). XZ lossless aggregate receipts only; raw hash manifest covers decompressed JSON. Independent agent source and result hashes preserved. No private checkpoints, learned weights, individual physiological journals, tokens or access data published. No new Flat execution in this stage. Different experimental sample-call scopes explicitly separated, never add them as physical organism ticks.
