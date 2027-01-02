# D04 — адаптация реализации exact count без изменения семантики
Вопрос: может ли внешний обучаемый GOA-dispatch выбирать реализацию той же операции лучше уже адаптивного Yellow? Не смешиваем count, blocks, selected, all, не подменяем exact простым приближением. Actual pinned D02 GY31 b7e13154 и Ultimate core 68e2ce…; source pin checking осуществляется фактическим адаптером. Все методы получают один и тот же неизменный Map/PatternIntent/finite separator/COUNT. 
Четыре implementations: (0) separator_adaptive + support_keys (internal adaptive), (1) separator + full Cartesian verifier, (2) enumerate + full verifier, (3) enumerate_independent + full qualification. Все qualified exact count сверяются с самостоятельным literal Cartesian raw observation oracle.

## Дизайн
48 FIT (seed2027010266), 48 HELD (seed2027010267, n4/8/12/16), 32 OOD shifted (seed2027010268, n20/24/28/32 с асимметричными доменами/плотностью). Path3, path4, triangle, square; sparse/mid/dense/skew. Exact observed matrices only. 1 920 actual unique held method/cap calls +192 FIT actual calls; 2 560 policy-cap results (shared exact calls reused across identical policy cap/method = no double counting physical calls). 2 330 qualified results, 230 cap refusals; все qualified точны, никакого count при failed qualification. Суммарный oracle count по независимым HELD мирам 82 891; shifted 568 609.
FIT only: static global best, static best by shape, density rule (mean observed degree density <.12 → independent enum; иначе internal adaptive), learned cost selector k=5 nearest same-family feature vectors, weighted log-work prediction. Seven observed features from current indexed slots: maximum domain size/log, product sizes/log, mean/min/max raw degree density, empty-slot rate, degree dispersion. OOD min/max expanded range → internal adaptive fallback. No HELD outcomes or hidden count in selector. 
Planner cost conservatively charges each slot lookup + all returned row references (only len used, not scanning values), arithmetic feature proxy and cost-model vector comparisons/sorting. Added to upstream logical-work ledger before call, remaining cap passed to Yellow. These are explicit abstract cost terms, not measured energy/cycles. Model-only sensitivity also reported. Max feature+planner fee3430, all evaluated caps≥16384; no cap exhausted during planning. For smaller caps implementation would need metered early cutoff before extracting features; this benchmark did not qualify that. Wall time actual local calls alternating order by case+cap including source pin verification, planner time added separately; no claim controlled universal speed or repeated device benchmark.

## Результаты
| HELD exact count | cap16K completion | cap65K completion | full total work | full median per world |
|---|---:|---:|---:|---:|
| internal adaptive | 44/48 | 48/48 | 265 941 | 3 286 |
| fixed separator | 44 | 48 | 267 956 | 3 694 |
| enumerate | 38 | 46 | 618 953 | 3 950 |
| independent enum | 38 | 46 | 900 963 | 4 606 |
| FIT global best | 44 | 48 | 265 941 | 3 286 |
| FIT shape best | 44 | 48 | 266 035 | 3 569 |
| density rule + fee | 44 | 48 | 288 535 | 3 682 |
| learned guard + fee | 44 | 48 | 323 431 | 4 554 |

FIT selected internal adaptive globally; shape static picked fixed separator for path3/path4/triangle, internal adaptive square. Learned picked 29 internal/19 fixed, OOD fallback3/48. Its chosen implementation genuinely saved 3 313 logical work units before ANY external feature/selection cost (−1.25%). But that small savings disappears when charge extraction+planning: +57 490 work (+21.62%), losses 48/48 compared with internal adaptive; density rule also loses work48/48. FIT shape best +94 work essentially tie, wins18/loss18/ties12. Even over-conservative feature cost accounting cannot create significant benefit from a method-only 1.25% reduction. 
Full paired local wall median delta relative internal adaptive: learned +435µs, density +215µs, shape static 0µs (shared identical runs when same method). Timing is noisy local proxy, not throughput/energy claim.

| shifted exact count | cap16K | cap65K | cap262K | full total work |
|---|---:|---:|---:|---:|
| internal adaptive | 16/32 | 29/32 | 32/32 | 835 910 |
| fixed separator | 16 | 29 | 32 | 830 437 |
| enumerate | 13 | 23 | 28 | 3 063 552 |
| independent enum | 14 | 20 | 27 | 5 035 293 |
| FIT shape best | 16 | 29 | 32 | 831 179 |
| density rule | 16 | 29 | 32 | 868 743 |
| learned guard | 16 | 29 | 32 | 897 479 |

All32 shifted worlds OOD, learned refuses transfer and uses internal adaptive but pays +7.36% overhead. Fixed separator −0.65% total work relative internal. Shape static −0.57%. No robust margin justifying extra learned selector. 
Narrow sparse negatives preserved: shifted sparse square n20 exact12, independent enum7814 work vs internal9206; n28 exact79, independent enum16312 vs internal19481. Enumeration can indeed win sparse queries, but current external feature selector did not reliably discover useful advantage. More promising if planner receives exact cheap structural summaries already available in existing HKB index rather than extracts them anew; must re-test under same output semantics and qualification. Do not select based on hidden actual result count.

## Gate
**HOLD external adaptive implementation dispatcher.** Existing internal adaptive support_keys remains strongest practical overall control for this sampled exact-count task. FIT family static is reasonable cheap calibration but near tie; exact sparse method can be considered explicitly. Do not use this negative result to remove operator semantic dispatch: selecting count vs witness vs hypothesis is a different decision. Stale source revision actual call refused without count. All output flags deny global completeness, inference proof, execution and HKB write. No native readout or GPU claim.

Reproduce from dispatch_d04:
    OPENBLAS_NUM_THREADS=1 python dispatch_lab.py
    python analyze.py
    OPENBLAS_NUM_THREADS=1 python -m unittest -v test_dispatch_lab
    sha256sum -c SHA256SUMS

4/4 tests. result.json includes wall timing that changes upon rerun. No upstream or Kaggle changes.
