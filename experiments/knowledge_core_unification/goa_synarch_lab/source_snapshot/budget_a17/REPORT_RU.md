# A17 — adaptive wavefront для точного остаточного сравнения

A16 показал, что парный контраст уменьшает консервативную неопределённость. Что если вычислять не всю остаточную матрицу сразу, а останавливать отдельный запрос сразу после невозможности доказательства выбранного победителя?

Базовый индивидуальный сертификат всегда сохранён. Каждый неразрешённый конкурент требует строгого положительного нижнего контраста. Если число таких сравнений больше предоставленного cap, данная семья сертификатов не может завершить допуск; пропускаем сравнения, возвращаем budget unresolved. При допустимом cap:
1. batch: все незакрытые сравнения;
2. ID и upper-first: скалярный early abort;
3. wave4_id и wave4_upper: не больше четырёх сравнений на живой запрос за шаг, векторизация across queries. Слабый нижний предел означает только неизвестность, а не доказательство неправильного кандидата.

Учитываем sort/packing, фактическое число pair arithmetic и CPU stage с аудитом. Прежняя панель позволила выбрать дополнительный сильный контроль unsorted wavefront, перед финальной проверкой заморожены новые seed 1733/1741/1747/1753. 384 matched panels, 49 152 запросов на вариант, два cap включают повторение тех же панелей. Canonical answer selection заранее фиксирован, oracle лишь проверяет интервал.

| Cap / тип | Допуск batch = все arms | batch pairs / ms | wave4_id pairs / ms | wave4_upper pairs / ms |
|---|---:|---:|---:|---:|
| 16 local | 1009/12288 | 26307 /31.21 | 15275 /69.12 | 13638 /65.21 |
| 16 dense | 0/12288 | 0 /24.25 | 0 /33.24 | 0 /62.36 |
| 127 local | 1015/12288 | 715535 /401.99 | 55852 /90.92 | 47183 /82.02 |
| 127 dense | 0/12288 | 1559055 /864.41 | 49292 /72.21 | 49152 /93.36 |

Independent base 218 local and 0 dense each cap; no base regression, exact acceptance equality at actual per-query level, zero false certificates and zero interval violations. Six more admits at full local cap. Dense: all failed to certify, no reason to spend full-contrast budget; unsorted wave4 cuts computation and observed stage ~12×. Local full cap hard-first ~4.9× faster than full batch; unsorted near as good ~4.4×. This is measured fixed-order audit-inclusive CPU stage over panels, not native/system speed. Low cap: batch wins locality, and simple early budget refusal suffices dense. Scalar upper uses less pair arithmetic than wave but takes more CPU. Sorting 1,572,864 entries per panel group is paid; unsorted saves this overhead, especially dense. No universal planner or adaptive learned routing justified.

Decision: explicit batch on low residual load; batched wavefront on high unresolved load where exact refusal likely; prioritize baseline first, choose geometry and proof type based on declared intent. No need to compute selector features when cap disqualifies the request. This is synthetic conditional geometric proof, no factual HKB or physical gain. 3/3 tests PASS, local NumPy.

Reproduction:
    OPENBLAS_NUM_THREADS=1 python -m unittest -v test_experiment
    OPENBLAS_NUM_THREADS=1 python experiment.py --out result.json
