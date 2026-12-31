# M311 — точное ускорение адаптивного пути за счёт partial-sum reuse

`admit_prefix` сканирует только новые координаты на каждом расширении 256→512→1024; exact integer sums FP32 bounded <2²⁴ как в RelationAtlas. Один lock текущего owner, кандидат вычисляется из поля, проверяется active source inventory и boundary margin; не доверяет caller candidate/weights и не добавляет отсутствующие цели. Opt-in `prepared_prefix=True` в detached TypedRelationComposition, исходный default/pin прежние. Единый owner-scoped read избегает повторного competition после собственного внутреннего декодирования; отдельно сравнивается с оригинальной двухэтапной qualification. 

Actual OEWN 107 519 competing IDs, 3 независимых atlas seed, 108 двух-/трёхшаговых query (по 36 на strata 1–3/4–10/11+ в сумме). 108/108 exact path/status/local witness sets vs scalar, 257/257 witness receipts и 174/174 paths идентичны; 108/108 после настоящего промежуточного revoke, 6/6 stale pin refuse. Cold owner query caches, одинаковые sources, source compilation excluded обеим.

Scalar mean 2.1084 s vs prepared 1.0651 s на 36 query (1.98×; seed 2.17×/1.73×/2.04×). Unit ровно совпадающий candidate+proof, tie policy, revocation, different layouts, composed parity. Это дополнительное ускорение уже adaptive baseline, не whole organism energy или CPU gain. [OEWN](https://en-word.net/downloads).
