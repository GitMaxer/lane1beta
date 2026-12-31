# M26 — credit по actual somatic event difference, независимая проверка
Base Wave16 6358798, Orange M25 d870998.
M25 stock FEP сравнивал sparse teacher event с dendritic sigmoid, подавлял активность. M26 повторяет FEP и проверяет causal local trace (e_t=.8 e_{t-1}+.2(s_t^{teacher}-s_t^{student})). Оба события actual native somatic spikes текущего тика, no future target. Передаётся только в имеющуюся DendriticTree.learn; Mesh видит spikes only. Не изменяется native runtime.
Fixed budget as M25: 2×12 train episodes, eta .005, amplitude12, gain.75, ticks16, held 24 per panel; new source seeds26101/26113 (256/512D), receivers26151/26171, stock/centered, FEP vs event trace, four arms bound/whole-Gram sham/flat/cue_only. 16 panels, 82944 isolated ticks, Gram max1.55e−15. No semantic/class target ID or offline speech decoder. Source-qualified real 64D VSA input cues, controlled sensor world.

Average over matched 4 panels per setting, held errors before→after:
|mode|stock FEP Hamming/Mesh|stock trace Hamming/Mesh|centered FEP Hamming/Mesh|centered trace Hamming/Mesh|
|---|---|---|---|---|
|bound|.10058→.30545 / .004761→.015785|.10058→.09736 / .004761→.004548|.11338→.09705 / .005571→.004513|.11338→.10711 / .005571→.004833|
|sham|.09781→.29678 / .004422→.015358|.09781→.09469 / .004422→.004338|.12389→.10563 / .006668→.004892|.12389→.11778 / .006668→.006168|
|flat|.10334→.30463 / .004894→.015734|.10334→.09977 / .004894→.004687|.11376→.09683 / .005591→.004511|.11376→.10666 / .005591→.004881|
|cue_only|.09257→.32895 / .004409→.016584|.09257→.09015 / .004409→.004313|.11776→.11089 / .005822→.005437|.11776→.11454 / .005822→.005463|

Bound stock FEP 0/4 improved vs event trace 4/4 Hamming and 4/4 Mesh. Spike count 255.72→255.76 instead of 186.47; no severe generic suppression. Centered FEP better on mean than trace despite latter improving 4/4 panels. Similar correction across sham and flat; bound beats sham stock2/4, centered3/4 by both error metrics. **Local credit stability improvement only, no specific M advantage, no complete cognition, no production qualification.** Need stronger discrimination of independently observed relative effect, local learning generalization beyond generic matching; do not activate in default.
Actual test_local_dendritic_intervention 1/1 PASS, full panel results M26_EVENT_CREDIT_RESULTS.json; run benchmark_event_credit --assets <root> --out <json>.
