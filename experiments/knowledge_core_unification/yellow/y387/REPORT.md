# Y387 — local spike-count conservation verified, trajectory-level gate fails
All three fixed fresh owners25001/25003/25007 completed on exact reviewed Wave19 runtime. 5,424 physical ticks,288 held+96 prototype attempts,96 paired source updates,49,152 exact final operator coords,144 invalid lexical controls refused. 3,072 admitted disposable local clones, no refusal, no actual count mismatch and no margin mismatch >2e-5; max actual prediction error1.90735e-5. 5,433 committed swaps, exactly same 192 tonic current units per active zone; no host extra step or post-comparator forced spike. All 36 event attempts per mode present. Clone computations are overhead not physical ticks. Per-state comparator count exact, but diverged recurrent trajectory differs.

|Arm|MSE frozen M|Masks /36|First Mesh/Spike identity /12|Temporal Mesh/Spike identity /12|Actual emitted spikes|
|---|---:|---:|---:|---:|---:|
|stock|0.12197230|0|2/0|3/3|720|
|keyed|0.00369610|36|3/0|10/10|760|
|shuffled|0.26096399|0|3/0|2/0|758|
|zero|0.12355050|0|2/0|3/3|720|
|swap_keyed|0.00369610|36|11/9|9/10|1299|
|swap_sham|0.00369610|36|4/2|4/3|1568|
|swap_wrong|0.26096399|0|0/0|0/1|1286|
|swap_zero|0.12355050|0|2/1|3/3|1152|

Correct allocation first-event source identification rises Mesh3/12→11/12 and spikes0/12→9/12, greater than shuffled/sham; temporal Mesh10/12→9/12 and spikes10/12→10/12, strict temporal both only1/3 owners. All three fail complete trajectory budget: emitted spikes760→1,299 (+70.9%), despite conservation relative to each local same-state counterfactual. This exposes recurrent amplification after local swaps, not a bug in exact comparator algebra. Actual source-support local transfer detailed in Y392, same reference trajectory feasibility in Y390. Full source masks36/36 retained, exact first independent M unchanged. No general speech/adoption or default activation. Complete raw digests published; opaque raw payload retained locally at publication.
