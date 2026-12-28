# CAM XLII — soft observed-logit trust bound для локального исторического replay

**Статус:** explicit diagnostic, по умолчанию off, not accepted. Не физический SWR и не end-to-end backpropagation.

## Математическая модель

В XXXVIII строгое ортогональное проектирование уменьшило изменение логитов на новом наблюдаемом подпространстве до FP32 округления, но одновременно отбросило большую часть старого полезного сигнала. Здесь мягкое ограничение, без нового глобального оптимизатора. Для фактически сохранённых old native readout features \(O\), наблюдаемых новых локальных признаков \(N\), текущего \(W\), \(E=\mathrm{onehot}(y)-\mathrm{softmax}(OW)\):

\[
\min_D\; \|OD-E\|_F^2+\lambda\|D\|_F^2+\mu\|ND\|_F^2.
\]

Пишем \(A=[O;\sqrt\mu N]\), \(Y=[E;0]\), решаем в dual Gram \(D=A^T(AA^T+\lambda I)^{-1}Y\), FP64 solve, radius cap \(\|D\|_F\le1\). Фиксированный geometric schedule \(\mu\), первая фактически допустимая **округлённая FP32** поправка с \(\max |NW'-NW|\le\epsilon\) и радиусом, иначе никакой записи. Не предположение монотонности max drift. Сертификат для конкретной наблюдаемой строки: если текущий запас победителя \(m>2\max|NW'-NW|\), решение argmax должно сохраниться; проверяем фактические изменённые победители. Это ограничение только зафиксированных новых обучающих признаков, не всех возможных live входов. Atomic local W write не является native learn_batch и не создаёт физические ticks.

## Дизайн

Заранее фиксированные \(\epsilon\in\{.025,.05,.10\}\), \(\lambda=.15\), radius1. Пилот геометрии на ранее сохранённых XXXVIII seed17/31/53 (без новой native оценки, без настройки лимитов по live eval). Новые actual seed61/67/71, один и тот же синтетический family inventory, общий old/new actual training, 129 attested historical rows и 350 new observed rows, matched native physical exposure. Контроль no replay; native error 16 реальных локальных SGD writes/seed; raw и exact-project W по XXXVIII; три soft caps. Сравнение не претендует на одинаковую вычислительную цену 16 локальных шагов и одного Gram solve.

## Реальный результат

| Метод | Historical stored-feature correct /129 | Historical CE (weighted) | Max observed new logit drift | Certified rows /350 | New winner changes |
|---|---:|---:|---:|---:|---:|
| no replay | 92 | 1.34651 | 0 | – | 0 |
| native error | 104 | 1.26204 | .735024 | 117 | 70 (all uncertified) |
| raw | 99 | 1.23601 | .206720 | – | – |
| exact protected | 94 | 1.30193 | 2.384e-6 | – | – |
| soft .025 | 94 | 1.28610 | .024049 | 337 | 0 |
| soft .05 | 94 | 1.27544 | .047796 | 319 | 0 |
| soft .10 | 96 | 1.26065 | .083609 | 299 | 7 (all uncertified) |

**9/9 soft proposals admitted**, actual selected μ=3/1/.3 respective caps on all three seeds. **0 certified winner violations**, 955 certificate checks across 3 arms (not unique independent observations). Direct primal vs dual FP64 maximum independent discrepancy 6.89e-14. 48 actual native SGD replay updates + 15 explicitly atomic Gram writes (6 controls, 9 soft); no additional physical ticks or Mesh credit in replay. Protected owner exact. Source SHA f2f4422e9e696ed54642425a29157fdf624f03c746d7a4ed431d15d8709e48dc.

### Live actual native evaluation (old/new/fresh)

| Метод | Conditional correct (72/102/66 positions) | Free completed correct (24/36/24 cases) |
|---|---|---|
| no replay | 32 / 37 / 20 | 4 / 2 / 0 |
| native error | **40 / 44 / 24** | **6 / 4 / 1** |
| raw | 33 / 37 / 22 | 4 / 2 / 0 |
| exact protected | 32 / 37 / 20 | 4 / 2 / 0 |
| soft .025 | 32 / 37 / 20 | 4 / 2 / 0 |
| soft .05 | 31 / 37 / 20 | 4 / 2 / 0 |
| soft .10 | 31 / 37 / 20 | 4 / 2 / 0 |

All both-correct free fork pairs=0. **Negative live result**: the improved historical-feature CE and observed drift control are valid, but no soft arm beats ordinary native error rehearsal or meaningfully improves live free generation. No promotion or generalization claim.

Raw [gzip JSON](cam_phase42_native_soft_replay_2026-12-28.json.gz) SHA b78b6484ab9dac61f1f1d443d9067000c5d9fab55acfdb2cfd964749611f9b40; independent [audit](cam_phase42_native_soft_replay_audit_2026-12-28.json) SHA 77cdb71b6ed1e15f62b68acfafb5d60772db4ba161fa163b6b1ebcefd20aff11. Actual source receipts, raw W, native update reconstruction, independent primal and stacked/explicit dual equations, fixed candidate schedule, rounded bound, actual winner certification and live scores verified.

## Research

- [GPM, ICLR 2021](https://arxiv.org/abs/2103.09762) / [QGPM, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/24e8b46430df965674221665816a4964-Abstract-Conference.html): subspace memory, selectively relaxed projection.
- [STABLE, 2026](https://arxiv.org/abs/2611.10655): adaptive drift control and margin protection.
- [Continual Learning through Control Minimization, 2026](https://arxiv.org/abs/2602.04542): competing learning and preservation signals; not reproducing their equilibrium network.
- [Replay and gradient alignment, PMLR 2026](https://proceedings.mlr.press/v330/abbes26a.html).
- [Continual-learning rules shape representational drift, 2026](https://arxiv.org/abs/2608.16141) and [loss of plasticity in deep continual learning, Nature](https://www.nature.com/articles/s41586-024-07711-7): overprotection can reduce plasticity; a stored feature is not equivalent to current native representation.

G3_tested=false; release_permitted=false.

Native error control same observed new rows had maximum drift .7350 and 70 winner changes (zero certified violation); nevertheless native error had better live results. This is measured stability–plasticity tradeoff, not global guarantee.

Regression: CPU contracts + CAM 3310 passed, 8 skipped, 15 subtests; NightLab + generation seam 1007 passed. No G3.
