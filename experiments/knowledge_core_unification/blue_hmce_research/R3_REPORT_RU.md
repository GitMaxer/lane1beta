# R3 — локальная source-history геометрия уменьшает статический сдвиг, но не гарантирует обучение

**Область:** DETACHED independent synthetic, на 9 уже исследованных R1 frozen worlds, новый причинный readout-operator test, не fresh seed efficacy и не native CA3/Cortex/Mesh/SLL, такты или генерация. Causal route только по фактическим ранее наблюдённым FIT source literal role/context/identity UTF8 spans; «правильная роль» не выводится самостоятельно, а дана свидетельством. Teacher label используется только в CE после выбора reference и направления. Один shared W 64×4 и одинаковый FIT teacher schedule, A→B/B→A, три target laws (relation, opposing parity, random negative). A/B здесь группы наблюдаемых ролей 0/1 и2/3, не typed quantitative/categorical properties. Bridge parameter budget из R1 остаётся различным; **readout capacity и фактическая доза равны**. Пререг `R3_PREREGISTRATION.md` до запуска; добавленная после первого мира attribution только проверяет уже записанные receipts, обучения не меняет.

## Направление и контроли

Latest earlier FIT same-identity+context, opposite phase role xor2, иначе opposite within-phase role xor1, else unavailable. Отдельно same-identity+role context xor1. Если current и earlier typed block cosine≥.9, убрать 0.5 параллельной составляющей; отличающийся блок оставляется. Никаких held anchors, teacher-guided routing, hard-null или margin protection. Наблюдавшийся role history выбрал 9,216 cross-phase refs, 11,514 within-phase, 6,918 unavailable по 18 relation runs (9 миров×2 направления, не умножаем квази-независимое evidence на 3 target law). 20,730 role-related masked updates; ослабление identity 20,730/20,730, context20,730, A19,883, B5,622, role0, path507. Context refs15,330 (role/identity общие, context block никогда не ослаблен). Actual mean angle per world role.2310–.2411 rad, context.1711–.1767 rad. История структурно правдоподобна, но это не биологический источник роли.

10 arms: stock physical full; adaptive physical full; adaptive typed full; role-local; norm sham (та же локальная норма, исходное направление); angle/norm sham (независимый source+step tangent); aligned signed-permutation control; fixed typed role-local; context local; context angle/norm sham. Aligned control преобразует и координаты, и оператор, и исходную W, т.е. начальные logits одинаковы. Это проверяет точную equivariance, а не специально плохой sham. Все arms actual common dose min(.035,min raw gain*.1 norm), один источник/teacher label, 0 zero budget.

## Реализованные контракты

- 54/54 world×task×order, 829,440 detached FP64 W update writes; max actual dose mismatch1.14492e-16, max over raw9.71445e-17 (float rounding); cumulative common dose48.1372–53.7600, 8,158 under-cap teacher positions. 5/5 independent unit tests, 54/54 route replay audit. Exact per-step angle/norm match max2.22045e-16 rad /4.44089e-16. Source index, earlier step+source reference, masks, angles, all direction norms **byte-identical across relation/opposing/random labels** для каждого seed/family/order; actual reconstruction max error2.22045e-16. Роль источника не извлечена из target.
- Aligned coordinate equivariance: max train score difference2.22045e-15, conjugate W error1.11022e-15, predictions exactly same 162/162 endpoints. Signed coordinate permutation plus correspondingly transformed operator can be behaviorally equivalent. Не считать arbitrary coordinate orientation преимуществом.
- CPU single thread sum45.99s, peak112,444KiB; отдельный independent attribution CPU39.33s. Ни одного native update или energy proxy в этих числах.

## Главное сравнение: relation, held novel /1152 old и /1152 new каждого порядка

«Old retained» = конкретный source case correct и до, и после новой фазы. Нельзя считать равные количества сохранением тех же знаний.

|Arm|A→B old prior / retained|A→B new final|B→A old prior / retained|B→A new final|
|---|---:|---:|---:|---:|
|Stock physical|747 /687|796|726 /646|791|
|Adaptive physical full|710 /636|776|715 /621|783|
|Adaptive typed full|577 /479|613|563 /470|641|
|Role-local|582 /476|606|553 /468|624|
|Role norm-sham|577 /479|613|563 /470|641|
|Role angle-sham|575 /480|609|567 /478|637|
|Aligned permutation|582 /476|606|553 /468|624|
|Fixed role-local|583 /495|617|575 /512|636|
|Context-local|585 /479|596|563 /466|624|
|Context angle-sham|579 /477|612|565 /471|636|

**Отрицательный первичный результат:** role-local ниже обоих matched shams на exact old retained и new final в каждом направлении; fixed role-local лучше adaptive role-local. Context-local не улучшает acquisition и удержание в совокупности. Stock physical остаётся лучшим на данном hidden relation law по old+new. Никакого default/promote.

### Secondary opposing parity и negative

Дополнительный binary (0/1 target в том же 4-logit W) opposing parity: role-local A→B prior533 retained385,new546 vs norm525/388,new525 и angle527/394,new520; B→A514/448,new515 vs norm524/434,new494 и angle524/443,new489. Это небольшая польза на заданной факторной parity, в одном порядке старые потеряны сильнее. При строгой literal role-pair проверке обе correct opposite ответы role-local только18/288 и17/288 против norm14/288 и12/288, angle14/288 и14/288, fixed-local23/288 и20/288. Context pair у role-local хуже norm (20 vs27,18 vs26). Даже предоставленная роль не обеспечивает надёжного смысла. Random-target new final остаётся близок четверти (282–299/1152), однако role-local same-old retained также растёт относительно norm (+18/+14): улучшения удержания могут быть свойством обычной конечной памяти, не emergent semantics. Не выбирать только favourable parity direction.

## Локализация: prior-read static displacement уменьшился, поведение — нет

После записи независимый аудитор реконструирует все causal refs/directions из точных raw receipt, без повторного обучения/подбора. Для реального rank-one `ΔW=y⊗error` score-displacement norm фиксированного ранее наблюдавшегося normalized read z = `abs(z·y/||y||)*||actual ΔW||`. Это detached static quantity, **не native dynamics**. Relation 20,730 actual earlier role refs: local mean .0187376 vs angle-sham .0217507 (**−13.9%**) vs norm-sham .0228922 (**−18.1%**); different-label prior subgroup6,849: .0195544 vs .0226463 vs .0238246. Context15,330 refs: local .0179647 vs angle .0211575 (**−15.1%**); different-label6,026: .0187809 vs .0219336. То есть измеренный локальный конфликт действительно уменьшен при одинаковой actual dose и angle/norm control; тем не менее total relation behavior не улучшился. Это сильная отрицательная локализация: статическая protection prior-read плюс независимые блоки недостаточны как универсальный способ нативного обучения. Нужна причинная фазо-/source-специфичная динамика с actual physical causal qualification (отдельная native stream), не произвольное усиление bridge или blind masking.

## Воспроизведение и receipts

`python3 test_local_history.py` (5/5); `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 local_history.py --r1 r1_primary_part1 r1_primary_part2 r1_primary_part3 --out NEW_R3`; `python3 summarize_r3.py --r3 NEW_R3 --out NEW_AGGREGATE.json`; `python3 r3_attribution.py --r1 r1_primary_part1 r1_primary_part2 r1_primary_part3 --r3 NEW_R3 --out NEW_ATTRIBUTION.json`. Фактически `r3_primary_part1/23` с полными NPZ write receipts (actual source index/teacher, prior reference step+source, masks, norm/angle, actual/preproposal/common dose, all W hash, endpoint W/predictions), source/model hashes связаны с R1. `R3_AGGREGATE.json`, `R3_ATTRIBUTION.json`, `R3_RAW_MANIFEST.sha256`. R1/R2 исходники и manifests не менялись.
