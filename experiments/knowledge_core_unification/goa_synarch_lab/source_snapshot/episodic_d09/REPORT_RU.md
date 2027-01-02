# D09 — episodic exact implementation choice без повторного чтения root partitions
Вдохновение: [ADOPT, Wang et al. (2023)](https://arxiv.org/abs/2307.16540), где адаптация порядка соединения использует обратную связь завершённых эпизодов и избегает повторной обработки уже пройденных частей. Здесь гораздо более узкий detached prototype, не реализация ADOPT, RL engine или worst-case guarantee. 
D04 внешний preplanner HOLD из-за стоимости признаков; D08 разница реализации full join небольшая. Проверяем, поможет ли дешёвая обратная связь внутри запроса, если root regions имеют разную плотность. **Только exact FULL tuple set**, не count-only; один неизменяемый typed finite scope, root variable0 разделяет результат на непересекающиеся partitions (каждый tuple имеет ровно один root). Никакого повторного вычисления одного root одной policy. D08 directional index/intersections/Meter reused. 
12 FIT seed2027010276 (path4,triangle,square), 12 stationary HELD seed2027010277,12 heterogeneous contiguous root density blocks seed2027010278,6 shifted seed2027010279 (larger asymmetric domains, reversed density pattern). Three exact arms: root-bound streaming indexed binary; multiway natural; multiway degree static order. Fixed global/family selected solely FIT actual work. Fixed methods build only plans they need, adaptive builds all potential plans. 
Cheap rule: cyclic+high observed root degree→degree multiway, otherwise binary. Online: cheap root metadata from already shared index (sum observed degree, low/high bucket), FIT prior mean normalized partition work per family,bucket,arm; up to6 exploratory partitions (one per arm/bucket if encountered); then min mean with updates only actual chosen completed measured work, no unchosen outcomes, labels or future root info. Every root output preserved, exact parity literal Cartesian oracle. 
Budget includes shared index once, relevant plan construction, root lookup/feature/selection/update, actual intersection/prefix/tuple output and aggregation. If cap fails, no partial full output or count (completed-root diagnostics not full result). Offline oracle ceiling uses min measured arm per root + optimistic minimum shared setup + output aggregation, **not an actionable policy** (cannot know alternative actual work before execution).

## Results
630 actual policy-cap calls (30 held scopes×7 policies×3 caps), 546 qualified exact full-set parity,84 defer. 548 distinct root partitions over all held worlds per single complete policy. Caps16K/65K/10M; all policies same completion within each panel (stationary8/12,12/12,12/12; heterogeneous8/12,12/12,12/12; shift2/6,6/6,6/6). No paired completion gain. 
| Full work | stationary12 | heterogeneous12 | shift6 |
|---|---:|---:|---:|
| fixed binary / global FIT best | 232633 | 237550 | 164821 |
| fixed multiway natural |239972|241659|168697|
| fixed multiway degree |241815|245146|170836|
| fixed family FIT best | **232423** | **236046** | **163613** |
| cheap rule |233850|239089|165668|
| online episodic |241288|243761|168352|
| non-actionable root oracle lower bound |228715|233908|162816|

FIT fixed family path4/triangle binary, square multiway natural, global binary. 
Online vs family +3.81%,+3.27%,+2.90%; paired wins1/12,1/12,0/6. Cheap root-degree rule +0.61%,+1.29%,+1.26%. Exploration45/208 stationary roots,72/200 heterogeneous,36/140 shifted. Oracle headroom only1.60%,0.91%,0.49% relative family fixed. Even perfect inaccessible future-work selection has little room to beat a good static operator on these small scopes; bounded exploration and plan costs overwhelm it. 
Observed wall median delta online vs family +95µs,+67µs,+89µs on initial valid run, alternating order by case+cap; no hardware speed/energy claim. Final raw timings separately stored. 
Scope validation added after pilot, exact logical work/status/root traces replay unchanged (only wall timing excluded). 5/5 tests incl disjoint partition ownership, no duplicate/missing, scope/purpose/family mismatch, exact cap and one-under, unused plan costs.

## Recommendation
**HOLD automatic episodic implementation choice on these small full-read tasks.** Strong fixed-family control is the right current default *for this detached benchmark*, not a native default change. Value of adaptation is bounded by the actual variation of performant algorithms across root regions; when oracle savings are already small, learning cannot overcome control overhead. 
Potential next research if workload changes: larger long-lived heterogeneous repeated queries, cheap preexisting context/index statistics, or measured hardware kernels where cross-region differences are much larger than planner cost. Preserve exact root ownership, preexisting plans/index reuse, stable source/version and no partial outputs. 
Do not generalize this negative to semantic operator dispatch (D07), active evidence acquisition (C06), or native cognitive adaptation. This experiment measures exact observed join implementation choice only. No HKB/physical writes.

Reproduce:
    python episodic_lab.py
    python -m unittest -v test_episodic_lab
    sha256sum -c SHA256SUMS

result.json timing-dependent; prebudget_result.json and prevalidation_result.json archived. D08 sibling source needed. No upstream or Kaggle changes.
