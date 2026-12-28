# CAM LXVII: exact scalar protection of historical native local feature margins

**Experimental, default-off.** Protect previously observed fixed historical features on actual native SGD readout writes. No hidden target injection, current feature replacement, replay during new training, or general feature-invariance guarantee.

## Mathematical mechanism and physical source

An actual historical native event bank is captured during common old training. For each feature x_i and its actual historical target t_i, evaluate the current fixed-feature margin m_i=min_{j≠t_i} x_iᵀ(W_{t_i}−W_j). Only initially positive margins >1e−5 are eligible; 83/121 historical rows. For admitted features choose fixed floor f_i=max(0,m_i−0.10). The actual local CE direction is the native error e on current native feature x, with step ΔW=a x eᵀ. Each historic target/competitor margin has slope d_ij=(x_iᵀx)(e_{t_i}−e_j). For all d_ij<0, bound the nonnegative scalar a≤(gap_ij−f_i)/(-d_ij), also ≤native gain. Calculate double-precision bound, preview actual rounded FP32 update, conservatively backtrack 0.999 then halve or zero until all protected pairs pass. Apply exactly the ordinary native _update_projector operation and verify exact preview equality. No modification of native physiological clocks, chemical samples, feature admission, mesh or optimizer semantics beyond the explicitly scoped SGD gain.

Pure numerical guard and native-source scope require actual physical frame, native CE + raw logits identity, exact event receipt, actual immutable bank digest, exact source pin and disposable receiver. Four matched arms native control, seeded random subset8, smallest positive margins subset8, all positive. This is a fixed historical feature constraint, not GEM/A-GEM, not gradient orthogonal projection, and not a guarantee of recalling the historical feature from a new cue.

## Fresh native results (463/467/479)

450 common old learning ticks, 1,360 matched new learning ticks across arms, 3,686 actual subsequent evaluation ticks (endogenous event and stopping schedules differ). Each arm independently restored actual complete original native state. Every certificate independently reconstructed from actual stored features/CE error/logits and rounded applied W. All floors held at every write; final minimum slack positive in each selected arm. No future/eval labels used.

| Metric across seeds | Native | Random 8 | Vulnerable 8 | All |
|---|---:|---:|---:|---:|
| Eligible initial fixed historical rows |83|83|83|83|
| Selected historical floor constraints |0|24|24|83|
| Original eligible rows still positive |50|78|80|83|
| All historical rows correct at end /121 |55|85|91|89|
| Actual native CE events |94|94|93|91|
| Actual nonzero native W writes |94|85|93|88|
| Gain limited |0|90|83|88|
| Zero gain |0|9|0|3|
| Actual rounded margin checks |0|146|144|161|
| Old conditional correct /72 |31|45|38|38|
| New conditional correct /51 |24|27|26|21|
| Fresh conditional correct /66 |31|34|31|28|
| Old/new/fresh eventful |72/51/66|71/51/66|67/47/62|63/45/57|
| Old/new/fresh free correct |1/1/1|8/2/4|6/2/3|6/1/3|

Random8 shows best aggregate actual live result: old +14/72, new +3/51, fresh +3/66. Random old increases on all three seeds, new/fresh decrease on 479, however. Vulnerable8 best fixed historical-bank accuracy (91/121), not best live result. Protecting all original positive margins keeps all 83 positive but reduces event availability and new/fresh unconditional correctness, a measurable stability–plasticity trade-off. No both-correct pairs in any arm; no claim that live language has generalized. Do not select or enable an arm based on this bounded fixture alone. Future larger independent 4×256 study, variance over random subset seeds, actual adapter geometry and cost should decide adoption.

Source bbf5dc3ffa2517bfc98fcc8049d286e57f5dca40b95d2bc2abcf1e1771093be8; [raw gzip JSON](cam_phase67_native_historical_margin_2026-12-28.json.gz) SHA e57351834b08f70202230346e34ee30f948cd907de70abc65f1e8c0aa2b1045f; [independent audit](cam_phase67_native_historical_margin_audit_2026-12-28.json) SHA f8aa759a3724e845b6b54017ae5b16c82553505b1ec027231ef709f3e03645c3.

## Research relation

[Gradient Episodic Memory](https://arxiv.org/abs/1706.08840); [A-GEM](https://arxiv.org/abs/1812.00420); [BrainTrace](https://www.nature.com/articles/s41467-026-68453-w); [Traces Propagation](https://arxiv.org/abs/2509.13053). These investigate different learning mechanisms, motivate separating gradient conflict, margin protection and physical online local credit; this is a distinct native rank-one interval certificate.

## Regression gates

Focused 2 passed. CPU contract + CAM: 3,399 passed, 8 skipped, 15 subtests passed (389.28s). NightLab/native generation: 1,007 passed (79.40s). Separate selections, not additive.

G3_tested=false; release_permitted=false.
