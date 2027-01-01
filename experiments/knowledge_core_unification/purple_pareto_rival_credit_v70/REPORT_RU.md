# P70 — единичный Pareto dual-rival / top3 feasibility test после отрицательного P66

**Механическая осуществимость, но не функциональное улучшение.** 48 архивных P59 teacher positions, stock pre/post W восстановлены, P66 protected controls exact byte parity. Никаких новых физических тиков/owners, обучения или runtime/default изменений; все48 strict candidate admissions по-прежнему отказаны. P59 strict whole-owner parity failed, A1 prior acquire 0/16. Использование архива, а не новый native experiment. Предыдущий P66 global-only direction улучшал current global gap, но уменьшал target-vs-other-content gap в 22/24 ONSET против protected CE. P70 проверяет, возможно ли на фиксированном угловом и actual W-path бюджете одновременно улучшить несколько конкурентов, не теряя прежние observation anchors.

## Единственная предварительно фиксированная постановка

Native teacher target t; ONSET четыре rival constraints: EOS и три сильнейших до записи токена non-EOS≠t по полному 50,257 vocab. STOP уже имеет t=EOS: три strongest pre-write non-EOS rival. Никаких подобранных заранее альтернативных rival lists. Действительный global rival обязан быть в списке. θ — ровно P66 schedule .35 × clip((.25−global_margin)/1.25, 0,1). Если θ=0, новую candidate ветку не создаём; нет альтернативного угла или порога при неуспехе. При низком margin зафиксирована строгая direction constraint ε=1e−4 (в единицах нормированного error coefficient); не изменяется после испытаний.

Обозначим u=e_CE/||e_CE||, q_i=onehot(t)−onehot(r_i), a_i=q_i·u. Требуем e_candidate=||e_CE||(cosθ u+sinθ z), ||z||=1, z⊥u и common-shift direction, и для всех i:
```
(q_i · e_candidate − q_i · e_CE)/||e_CE|| >= ε
A_i = projection_tangent(q_i)
b_i = ((1−cosθ)*a_i + ε)/sinθ
A_i·z >= b_i
```
У настоящего CE a_i>0; все b_i>0. Для проверки возможности вычисляем минимум ||z||₂ при Az≥b. K≤4: перечислены все активные множества KKT, primal feasibility, λ≥0; min-norm solution z=Aᵀλ. Если ||z||≤1, нормализация вверх только увеличивает эти положительные левые части. Если найденная неотрицательная λ доказывает (λ·b)/||Aᵀλ||>1, ограничение единичного бюджета невыполнимо; нулевой tangent с положительным b также точный отказ. При численной неоднозначности — UNASSESSED, без объявления математической невозможности. Проверка повторяет все directional constraints после float32 conversion. **Это feasibility solution, не произвольный weighted average, не максимизация каждого margin отдельно или доказательство на других углах.**

Sham при том же θ и CE norm имеет deterministic orthogonal tangent на восьми словарных координатах вне target, EOS, всех constrained rivals и прошлых anchor targets. Не меняем направление/угол по held outcomes. Предыдущие четыре хронологически наблюдавшихся read ряда (различные source×phase, исключён текущий source) защищены тем же nullspace projection и matched norm, что P66. При недостаточном residual <.05 — no candidate. В точном native rank-one `_update_projector` сравниваются private same-pre-W: protected CE, angle sham и Pareto candidate; actual rounded per-position W path сравнивается со stock (relative≤2e−5), не declared gain. Оригинальный stock W только для продвижения фактической цепочки; каждую альтернативную матрицу сразу уничтожаем. Сравнение true post-write global/nonEOS rivals по **всем**50,257, отдельный EOS margin для ONSET, а также все frozen rival margins и prior-anchor full-score drift. Никакого target injection или logits mutation в free inference.

## 27/27 механически feasible; 0 дополнительных teacher winners

| Phase | low-margin expressed turn /24 | feasible & matched | all fixed AND true margins better vs both controls | additional correct vs either protected comparator |
|---|---:|---:|---:|---:|
| ONSET |24|24|24|0|
| STOP |3|3|3|0|

21 STOP high margin: NO_LOW_MARGIN_TURN, no candidate; ordinary protected CE retained as diagnostic comparator, not authorization. KKT required tangent norm ONSET .121275–.667736, STOP .085007–.195931, all below1 at fixed angle. Minimum normalized actual directional improvement across frozen constraints .02831 ONSET, .05073 STOP: numerically feasible in this archive. There is one ONSET post-write global rival outside frozen set; actual full-vocab recomputation still shows improvement against both protected controls. Zero non-EOS/EOS/global worsening against either protected comparator on the 27 feasible turns.

| Phase and compared subset | Stock true post-teacher winner | protected CE | angle sham | Pareto candidate |
|---|---:|---:|---:|---:|
| ONSET (24 turned) |3/24|2/24|2/24|2/24|
| STOP (3 turned) |3/3|2/3|2/3|2/3|
| STOP all24 (arithmetic policy combines candidate3 + protected CE21, no new run) |24/24|23/24|23/24|23/24|

Same-position actual FP32 W-path max per-row relative error6.158e−6. Sum ONSET stock9.215490 / protected9.215486 / sham9.215470 / candidate9.215533 (spread6.294e−5). STOP turned subset stock.93126449 / protected .93126440 / sham .93126333 / candidate .93126634. Full STOP policy sum (three candidate+21 protected, arithmetic) 8.646066 vs stock8.646068/protected8.646064/sham8.646063. These are matched budgets, not equal operators or energy. A total of 48 stock updates to reconstruct pre-W, 48 protected CE/48 sham and 27 candidate detached update computations on same pre-W =171 rank-one calculations, no physical ticks.

Prior observation anchor max full score drift ONSET Pareto8.583e−6 vs stock.763161; STOP turned Pareto1.192e−6 vs stock.642938; no projected control or candidate prior anchor winner flips (stock 2 ONSET +3 STOP turned). Only current-W score preservation at historical teacher reads; actual A not acquired, so this is not knowledge retention. No bit-exact anchor score equality claim.

### Comparison to earlier P66 global-only direction (same actual source, teacher, pre-W and anchor policy)

P70 beats P66 non-EOS margin in 23/24 ONSET (median +.072828) while true global margin lower in 23/24 (median −.059542). STOP turned global lower all3 (median −.029212), no additional correct; same actual per-position protected control and stock score SHAs verified against P66. This is the expected multi-constraint tradeoff, not universal superiority; P70 repairs P66-style lexical/EOS tradeoff **relative to protected CE + sham**, at the cost of smaller global margin improvement relative to single-rival P66. We have no evidence that one teacher credit direction with balanced margin alone changes the correct answer.

## Decision

M11/M13 no-go for native activation. We can mechanically enforce simultaneous rival improvements at the inspected snapshots, but **zero additional actual teacher winners**, let alone acquisition/retention. Stronger source-current/fact+owner and jointly acquired A gates remain unmet. Do not iterate angle/threshold until success or substitute wider D; causal follow-up should examine source-to-motor physical trajectory, stronger role composition and multi-step genuinely acquired owner with independent held groups and complete native EOS. This diagnostic can later reject candidate updates that merely suppress EOS or move loss into another high-vocab rival, without claiming improved learning.

## Reproducibility

Use P59's exact pinned complete archive and AUDIT from its reproduce.sh, and existing Purple `experiments/knowledge_core_unification/purple_adaptive_global_credit_v66` directory. P70 verifies P66 code/results SHA, P59 archive pins through P66 parser, native writer SHA, exact actual stock W progression and same P66 protected CE full scores at every position. No duplicate raw, weights or runtime edits. Original archive file pins, P66 result/code pins in `replay_p70.py`. CPU Torch2.6.0 and numpy; identical environment for byte-exact replay. With P59 raw original data, P66 path and pinned runtime PYTHONPATH:
```bash
P66_DIR=/path/to/purple_adaptive_global_credit_v66 \
 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 python replay_p70.py /path/to/p59/raw /path/to/p59/AUDIT.json --out replay.json
cmp replay.json RESULTS.json
P66_DIR=/path/to/purple_adaptive_global_credit_v66 \
 PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_pareto
```
12 detached mathematical/actual native writer fixture tests passed, including joint infeasibility despite individually possible constraints, conflict no fabricated result, angle/norm and old anchor control, and fixed-rival improvement without true global improvement negative. The real archive replay is separate and exact; no new native physiology. 
