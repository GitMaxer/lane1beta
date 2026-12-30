# R16 — компиляция зафиксированных геометрических признаков, точность и вычислительная цена

**Итог:** точное feature pruning без переобучения возможно. Компилированные ненулевые monomial coordinates + zero-fill и исходное dense matrix arithmetic дают **бит-в-бит исходные FP64 scores**. Прямое sparse reduction **не** бит-эквивалентно, даже если исходные feature values точные; source-only numerical guard сохраняет все референсные решения, но исходная реализация guard всё ещё платит полную dense работу для error bound. Никакого native owner, обучения или held tuning.

## Что компилировалось

Из точных зафиксированных R15 primary/reserve CAL matrices, только `fixed_poly`, `adaptive_poly`, `typed_local_poly` (96 моделей/семейство, 288 всего, 384 ветви и 288 union plans). Модель/поддержка не менялись. Перевод реальных ненулевых коэффициентов в DAG исходных literal features, пар и троек; минимальный необходимый набор дополнительных pair products для каждой тройки найден bounded exact branch-and-bound с повторным использованием уже нужных пар. Все 672 pair-cover plan доказали optimum в заданном лимите (max358 search nodes). Контекст и nuisance только при реально активной координате. Unknown context typed branch без authority отказывает, не выбирает произвольный тип. Contradictory gate остаётся exact veto до deterministic output.

| Frozen семейство | Median активных features на actually selected source | Median feature multiplies | Actual weight multiplies | Both-bank union feature multiplies (phase B median) |
|---|---:|---:|---:|---:|
| typed local poly | 35/193 | 31 | 40 (одна source-authorized ветвь; обе80) | 37.5 |
| fixed poly | 63/193 | 60.5 | 80 | 60.5 |
| adaptive poly | 62/193 | 58 | ≤80 | 56.5 |

Reference full dictionary фактически232 feature multiplication, идеальная pair-reuse176. Typed selected branch median feature computation ~86.6% меньше reference232 и ~82.4% меньше176; реальный union фазового context bank тоже значительно меньше. Source literal authority must remain qualified before selecting one bank; cannot use branch label guessed from vector. No hidden target. Counts не являются native energy/latency.

## Точность ровно на исходных frozen источниках

55,296 source read checks (normal/missing context, both phases, all worlds and seed/order). 9,216 typed missing actual context refusals, 46,080 scored compiled reads. 7,680 дополнительно численно проверенных contradictory source-quality refusals (ещё typed missing refusal входит в отдельную категорию). 12,796 authorized reference decisions. **46,080/46,080 exact dense-verifier FP64 bytes** после zero-fill неиспользуемых source coordinates (фактические активные values идентичны исходной полной library). Это сохраняет exact scores, но требует всё ещё dense матричного умножения8×193=1544 MAC.

Deployed sparse dot active support only: 1,368/46,080 FP64 vectors bit-identical, max absolute error2.66454e−15; **182 исходных source sign/authorization decisions differ** без guard вследствие суммирования/порогов. Pure source-only conservative floating-point bound выбирает точный dense numerical fallback на 911/46,080, не смотрит на output target. Итог **46,080/46,080 exact decisions/qualification**, 0 bound violations, но exact raw-score bytes лишь 2,156/46,080 с guard (fallback + случайно exact sparse). Это **decision-equivalent**, не score-exact режим. Independent strict margin audit: score hashes verified, original strict joint margin1e−8 min absolute distance3.9653e−5, ни одного near crossing без exact fallback, no held tuning. Actual original logits unchanged only zero-fill+dense verifier.

## Честная вычислительная стоимость

Исходный R16 guard вычисляет `sum(abs(matrix*x))` для conservative bound, что фактически всё ещё выполняет все1544 per-source multiplications. Поэтому нельзя продавать этот guard как эффективный sparse deployment на основании feature-math savings. При reference232 +1544 dense=1776 arithmetic multiplications, compiled-feature+dense verifier mean typed1573.54, fixed1598.15, adaptive1596.83 (exact scores, modest reference reduction). Исходный guarded sparse total mean **1725.12 typed,1688.70 fixed,1685.67 adaptive**, учитывая feature+nonzero weight operations, полную dense bound работу1544 и actual dense fallback cost1544; против intended unguarded sparse reference232+80 это гораздо дороже. Не считать только median feature multiplications за общий выигрыш. В качестве малого timing fixture (feature math only, 640 calls, без parsing/hash/weight/guard/native): reference≈.0229s, compiled typed≈.0108s, fixed≈.0168s, adaptive≈.0169s. Это лишь feature math на CPU, не runtime организма. Следующий отдельный R16b: precompute conservative row bounds once from frozen weights and source feature |x|≤1, remove per-source dense bound work, preserve exact authority/decision with explicit out-of-range refusal.

## Reproduction

`compile_frozen_monomials.py` читаeт exact primary/reserve gzip R15 (SHA verified), source inventories; `audit_r16_strict_margin.py` независимо joins frozen scores/source, exact plan/mask/threshold and strict1e−8 margin safety. Повторный запуск дал `receipts.jsonl.gz` и summary побайтно одинаковые; timing намеренно не входит в deterministic outputs. Original R15 source models/predictions untouched. `r16_compile/receipts.jsonl.gz`, `summary.json`, `TIMING.json`, `R16_STRICT_MARGIN_AUDIT.json`, manifest. No native change/promotion.
