# M252 — M выводится из самих HKB-свидетельств, без доверия внешнему model pin

Предыдущий M250 связывал внешний chart с receipts, но сам pin не доказывает derivation. Новый detached DerivedExperienceField реконструирует ровно из актуальных signed-47 sensor triads existing ExperienceCore. Один независимый actor на vote, точная current receipt, scope/context/predicate, FIT/CAL partition; никакого внешнего матричного набора или внешнего fingerprint. Неизвестная/частичная geometry отказывается. Фиксированный tanh физического sensor summary, без масштабов из held. Для `A=[1,x]`, остатка `R=y-x`, `W=(AᵀA+λI)⁻¹AᵀR`, SVD residual axes, CAL выбирает ridge/rank (0/4/8/14/full), bounded x+AW. Это прогноз, никогда не evidence.

6 перекрывающихся actor-disjoint panels, в каждом 37 FIT, 13 CAL, 13 HELD (78 held cases; не 78 независимых людей). Held bounded normalized MSE:

| Variant | MSE |
|---|---:|
| Physical prior |.104344|
| Full HKB-derived |.074926|
| Two disjoint source shards average |.082385|
| Survivor only after source withdrawal |.087872|
| Repaired shard ensemble |.083234|
| Full retrained without withdrawn source |.075060|

Полная модель лучше prior 6/6, −28,2% aggregate; full effective rank37 выбран 6/6, **не аргумент за компрессию до 14**. Два меньших независимых chart хуже full, хотя surviving shard сохраняет предсказания точно и продолжает превосходить prior aggregate. Local rebuild не быстрее reliably: owner reconstruction dominates; не заявляем ускорение.

3666/3666 unaffected survivor coordinates, 3666/3666 full cold exact, 3666/3666 repaired local cold exact, 3648 target-shard coordinates изменены после удаления одной FIT observation; 30/30 stale receipt/generation refusals. Unrelated publication fresh requalification preserves exact model/digest. 2/2 focused unit tests. Same-process deterministic numerical replay, не privacy-certified machine unlearning и не native semantics. Источники: [KIT](https://doi.org/10.1089/big.2016.0028), [certified data removal](https://arxiv.org/abs/1911.03030), [numerical least squares downdating](https://epubs.siam.org/doi/10.1137/S089547989222895X). Далее проверка source-current recomputation на реальном организме; не заменять global owner.
