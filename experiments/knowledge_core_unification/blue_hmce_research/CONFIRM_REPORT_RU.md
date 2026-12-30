# Независимый frozen confirmation seed5381 — R1/R2/R3

Отдельный seed5381, reserved до первого R1, все3 мира local/sparse_mix/global_mix, без выбора favorable seed, layout, параметров, target или local update. Exact V1 source SHA `ca2a99f6…` и frozen R1/R2/R3 код. Это новый синтетический DGP seed, не native owner/генерация/такты. Полные исходные source/geometry/update receipts отдельным архивом. Основные R1/R2/R3 не изменены.

## R1

3/3 мира, 7,104 distinct sources ×8 geometry arms, 56,832 receipts, 73.21s CPU peak198,724KiB. На physical64 held novel combination (/768): stock592, A-only586, B-only598, fixed599, adaptive599, dense-matched596, full dense596, sham597. Совпадает с primary отсутствием надёжного выигрыша над fixed/sham. Strict supplied role/context pair both-correct adaptive5/96 и10/96 против sham2/96 и2/96; dense-matched8/96 и13/96, dense8/96 и15/96. Ordered path held both adaptive40/192 vs sham22/192, fixed38/192, dense-matched46/192 (сильнее adaptive), dense37/192; статический path omitted 0. Новое чуть более выраженное преимущество над sham по path, но не dominance над matched upper-budget dense/fixed. Смысл и путь supplied witnesses, не role discovery. Adaptive bridge budget864/896/772, matched dense768/768/640, dense2424 — точное equal active budget не заявляется.

## R2

24/24 runs, 294,912 actual detached FP64 W writes, actual common-dose mismatch≤1.31839e-16. Physical held novel old prior/same retained/new final (/384 each): A→B stock256/225/255, adaptive264/221/257, fixed263/221/259, sham260/218/246. B→A stock233/189/280, adaptive229/181/282, fixed234/186/279, sham222/176/277. Adaptive выигрывает немного у sham, но удержание хуже stock в обоих порядках; fixed сравним. Это не опровергает negative primary.

## R3

18/18 complete fresh runs, 276,480 detached matched-dose actual W writes, max mismatch1.11022e-16; role/context sham angle≤2.22045e-16, norm≤4.44089e-16. Aligned transformed operator exact predictions54/54 endpoints, actual conjugacy error≤6.66134e-16; source-label-independent route replay18/18 (max2.22045e-16), separate 12.96s audit. Causal source selection неизменна при смене labels. 

Relation held novel old prior/retained/new final:

|Arm|A→B|B→A|
|---|---:|---:|
|Stock physical|256/225/256|234/189/281|
|Role-local|202/170/184|166/134/216|
|Norm-sham|202/175/197|167/137/224|
|Angle-sham|202/178/195|166/135/227|
|Fixed role-local|206/187/192|172/160/228|

**Независимо подтверждён отрицательный relation result:** роль-local проигрывает обоим matched shams по acquisition/retention, fixed-local лучше adaptive-local. Opposing parity вновь более узкий benefit: A→B role-local147/139/195 vs norm151/141/184, angle150/138/184; B→A181/158/151 vs norm188/147/146, angle189/150/151. Однако supplied strict role pair only12/96 and7/96 vs fixed-local15/96 and11/96; context6/96,8/96. Random negative held near chance, role-local retained sometimes grows without semantic evidence; no promotion. Fresh new seed подтверждает, что локальная статическая интерференция и видимая геометрическая различимость **недостаточны универсальным решением**. Следующий ход — source-observed ролевая привязка identity & ordered path с причинным обучаемым локальным оператором, отдельно от глобального readout.

Архивы `confirm_r1`, `confirm_r2`, `confirm_r3`, aggregate JSON/attribution, full logs; воспроизвести `benchmark.py --out NEW_R1 --seeds 5381 --families local sparse_mix global_mix`, `continual.py --r1 NEW_R1 --out NEW_R2`, `local_history.py --r1 NEW_R1 --out NEW_R3`, `r3_attribution.py --r1 NEW_R1 --r3 NEW_R3 --out NEW_AUDIT.json`, CPU threads1. Главные R1/R2/R3 manifests остаются прежними.
