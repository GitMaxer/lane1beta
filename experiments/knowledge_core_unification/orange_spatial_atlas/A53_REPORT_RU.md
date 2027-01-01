# A53 — восстановление геометрии C на ограниченном фазовом многообразии

Мотивация: Habashy & Eliasmith, [Geodesic Flow Matching for Denoising High-Dimensional Structured Representations](https://proceedings.mlr.press/v306/habashy26a.html), ICML 2026: у SSP правильная фазовая геометрия существенна для восстановления. Здесь **не** воспроизводится trained flow matching. Реализована отдельная маломерная аналитическая inverse: фундаментальные pure anchors, bounded cyclic/noncyclic coordinates, minimization `||FPE(x) - noisy_C||²` с точным градиентом, несколько bounded starts, один доступный FIT-nearest init. Возвращается candidate geometry, не факт, не разрешение на действие. Контроли: raw, глобальная нормализация, независимая нормировка каждой complex plane (torus), чистые anchors, CAL-selected linear inverse ridge, nearest-FIT. Не использованы target или HELD labels в optimizer.

HAPT 174 записей/29 участников, трёх новых participant-disjoint resplits 11301–3 (12 FIT/7 CAL/10 HELD), 180 HELD point trials на width/noise. В 256/512D дополнительные гармоники того же наблюдаемого 5D источника, **избыточность, не новое знание**. Пары synthetic additive relative L2 noise. Mean relative C error:
| ширина | noise | torus | ridge | nearest FIT | bounded manifold |
|---:|---:|---:|---:|---:|---:|
|64|.15|.106|.085|.149|.039|
|64|.45|.334|.245|.170|.123|
|64|.90|.690|.406|**.213**|.232|
|256|.15|.107|.047|.154|.021|
|256|.45|.335|.126|.159|.061|
|256|.90|.693|.224|.171|.117|
|512|.15|.106|.033|.156|.014|
|512|.45|.334|.091|.158|.044|
|512|.90|.697|.173|.167|.082|

При сильном шуме .9 ошибка координат (cyclic-normalized) для manifold64 .0867 против nearest .0751; 256 .0402 против .0586, 512 .0280 против .0568. Поэтому нельзя обещать гарантированную инверсию произвольного C64. В 8/9 ширина×noise случаев лучший mean C среди этих контролей; сильный nearest побеждает при 64D/.9. CAL gate 95th residual (не source authority) принимает 1506/1620 held candidates, 0/1620 случайных off-manifold фаз с правильными радиусами. **On-manifold impostor, source ID или истинность наблюдения отсюда не различимы.** Для точных наблюдаемых updates сохранять исходную wire и ledger, не переписывать source с помощью projection. 
