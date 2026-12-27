# Round 09 — actual ATP reader/writer admission

Baseline `6a96b858cf2ecc0ca84bc3a9ee229e640f9ae02f`. CPU Torch 2.6.0; native tiny Flat 2×32, not a G3 checkpoint. No trainer, GPU, chemistry equation, homeostasis policy, main or remote modification.

## Confirmed boundary defect (E5/I4/C1/R1 = 15)

ATP is owned as a **fraction per physical zone**. The physiology writer validates CPU floating vector geometry, finite extrema and [0,1] range, but the earlier plasticity reader trusted only its mean. Adaptive dwell checked finite/nonnegative components, not upper bound or physical zone count. Valid mean could therefore conceal impossible local energy and admit real work.

Baseline witness: actual zonal ATP [0.1,1.1] (float64), mean .6000000000000001. Native f_mod=.39000000000000007, Flat language gain=.8580000000000002; adaptive dwell at value=.5 allocates 2/4 ticks in both chemistry-on and chemistry-off. Actual public `train_wave_with_neuromodulator_reward` with a disposable pair stimulus[1], response[3,4], dendritic-only, registers readout columns [3,4,31] from [] before the first physical advance rejects zone_atp. **Complete runtime SHA changes at physical tick 0** on both actuation modes. The failed training was not a successful biological update, but did already mutate the readout and pre-pair state.

Share the existing finite/shape/range fraction-pool admission between writer and f_mod reader, before bundle is published; reuse it in adaptive dwell and in chemistry-off ablation (including an explicitly passed historical bundle). No new ATP threshold, global mean, local mask, reward or sleep rule. Retain the original FP32/64 mean arithmetic, existing legacy error prefix and same runtime state schema. The ATP owner was already CPU-only at the physical writer boundary, so this introduces no mandatory GPU transfer.

## Verified controls and tests

New tests 11/11 vs exact baseline 2/11 (nine concrete red cases), 185 prior regressions all green on both versions. Combined **196 passed** candidate vs **187 passed/9 failed** baseline. Tests cover two invalid mean-cancellation pools, malformed physical shape/count, readers and zero-duration physiology call, public actual training before any vocabulary mutation, native adaptive dwell in both chemistry modes, explicit historical ablation bundle, and valid heterogeneous energy. Rejected actual training now leaves raw full state SHA, empty readout vocabulary and physical tick0 exact. Rejected dwell and direct reader states likewise unchanged.

[Raw parity evidence](round-09-metabolic-evidence.json) and `tools/probes/nightlab_round09_metabolic.py`: exact original five changed methods recovered by AST, same owner/anchor restored for both arms. 6/6 arms, each 3 actual physical ticks (18 per version): energy full [1,1], heterogeneous [.1,1], depleted [.05,.05] × actuation enabled/disabled. Every raw full state SHA at every tick, actual physical output, budget, gate, and local availability receipt equal. No projection. The high-ATP zone in mixed case genuinely records local FEP, low-ATP zone does not; depleted zones both lack FEP and f_mod is exactly zero in all sampled ticks. Example tick1 mixed ON: raw/applied=.3575451710097766, mask [False,True]; tick1 depleted ON/OFF: raw/applied/post=0, mask [False,False]. This distinguishes resource admission from a claim that every separately owned homeostatic/vesicle/sleep process must stop.

Additional exploratory test: 64 physical ticks with both zones initially .05 and training active, actual monitor window64, 1ms regulation cadence, explicit local scaling interval 1ms for visibility. Native trace remained silent, criticality not ready, ATP recovered to .05989468/.05989489. Thus no evidence from this arm that measured homeostasis may or may not adjust long-term weights while energy depleted; do not conclude absence of that pathway from silence. Current controller receives training capability, not per-zone energy mask, and has separately owned transient/synaptic scaling contracts. Any future policy comparison must distinguish physiological maintenance, protective scaling, task learning, and explicit sleep transfer, rather than blanket-disable regulators on low ATP.

No claim of G3 occurrence or end-to-end speed improvement. Added reduction is over the small resident CPU zonal fraction vector, not model tensors; full runtime cost unmeasured.

## Reproduction

`PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_nightlab_round09_metabolic_admission.py tests/test_v20_physiology.py tests/test_v20_metabolic_i07_regressions.py tests/test_wave33_integrated_integrity.py tests/test_wave38_chemistry_interference.py tests/test_wave30_chemistry_integrity.py tests/test_nightlab_03_energy_receipts.py`

`PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python tools/probes/nightlab_round09_metabolic.py`
