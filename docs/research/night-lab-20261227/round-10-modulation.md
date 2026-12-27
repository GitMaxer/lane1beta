# Round 10 — authoritative transmitter, phase and gate receipts

Exact baseline `801dbae4789897b401818626866c82b080418c0c`. CPU Torch 2.6.0; tiny native Flat 2×32, not G3, GPU or learned checkpoint. No trainer, learning equation, transmitter law, main or remote modifications.

## A. Invalid raw chemistry or phase authorizes actual pre-pair writes (E5/I4/C1/R1 = 15)

Distinct from the Round09 ATP fraction defect: valid zonal ATP, but the live bundle only checked scalar finiteness, not existing physical owner bounds. With tonic DA=-.1, ordinary NE offsets the negative concentration, publishing f_mod=.04999999999999999 and Flat gain .10999999999999999. With raw signed phasic=2.1 (owner limit ±2), published gate=.65. With restored is_awake=1, bundle silently converts it to True. Real `train_wave_with_neuromodulator_reward` admitted all three cases to prepare readout columns [3,4,31] from [], then the existing physical writer rejected the transmitter/phase. Complete raw runtime digest changed despite physical tick0. Demonstrated with chemistry actuation both ON and OFF.

Factor the existing scalar chemistry/phase/clock/receipt-count admission into a shared helper; authoritative `bundle()` checks it before publishing actuators, including zero-duration physiology call, reward preflight and native training. Chemistry-off dwell also checks the physical owner: ablation does not license a state that the next tick cannot admit. Keep standalone f_mod's historical mathematical semantics (including a deliberate out-of-range eCB saturation probe) untouched. No new bounds, rates, receptor effects, gate floors or migration. The existing physical writer owns the same checks as before. No new tensor reductions in live scalar validation.

Additional actual chronology witness: after actual `request_sleep()` at same physical tick0, old awake raw bundle passed to `life.modulator_bundle(core, old)` incorrectly produces awake=True, phase=awake, f_mod=.65 in ON (fresh owner NREM, f_mod0); OFF produces f_mod0 but falsely awake. A reward also changes the raw phasic owner without advancing tick, so tick equality is insufficient. Explicit supplied receipts now compare raw scalar chemistry fields and clock/phase/awake, including type and signed zero, to the current owner. **No unconditional second canonical bundle or extra tensor reduction**; tensor-derived f_mod/p_release/mean values remain trusted from the original native producer immediately preceding this hot seam. This is a scalar-source admission check, not full cryptographic snapshot authentication or a general historical importer.

## B. Gate/load and phase receipt ownership (E5/I2/C1/R0 = 13)

Real Integrated.tick publishes zone_learning_enabled=[True,True] and actual previous effective load [0.05,0.05]. Public telemetry returned aliased nested lists. Editing returned permission to [False,True], or effective_load[0]=123, changed corresponding live owner fields and complete runtime SHA although no physical event occurred. Actual NREM→REM phase event dictionaries likewise aliased through public telemetry. Deep-copy last_tick, phase_events and physiology last_inputs when returning public receipts only. No state schema or physical changes. Scope is these three blocks, not every unrelated telemetry field.

## C. Native signed-DA/phase chronology (E4/I4/C1/R0 = 15, offline)

[Raw evidence](round-10-modulation-evidence.json), produced by `tools/probes/nightlab_round10_modulation.py` against the exact old six changed owner methods extracted by AST, same owner/anchor restored. 6/6 arms: positive reward, negative reward and explicit near-boundary NREM→REM starting state, each × chemistry ON/OFF. Three actual native physical ticks per arm (18 per version): raw full-state digests at every tick, outputs, public telemetry and modulation receipts equal exactly. No projection.

- ON negative RPE: tick1 pre raw phasic=-.05, current owner decays to -.049502491687458405. Real limbic and hippocampal contributions produce **+.45103294114392584** at this physical frame and both active column contexts. Fresh post-tick raw bundle remains -.049502491687458405. Positive RPE produces +.5500379245188427 effective DA. This is different source/time evidence, not proof that learning must be negative whenever RPE is negative. Do not silently clamp transient aggregate to owner's signed impulse range or substitute a fresh raw bundle for the frame.
- Actual NREM→REM tick1: raw phasic -.0495024916874584, effective frame DA +.4504975083125416; f_mod raw/applied/post=0, both zone permissions false and local FEP unavailable. Nonzero/positive DA does not prove local cortical teaching. This is not a statement about separate sleep-consolidation operators.
- Chemistry OFF: every actual effective frame DA and active-column DA=0, while signed raw owner still decays with its original sign. Dwell reads current raw reward before the tick when ON, nominal zero when OFF. Phase transition and ATP/pressure permission remain physical. These independent receipts should be pinned when comparing training observations; no change to delayed-credit learning policy. No actual G3 claim.

## Gates

Final candidate **184 passed +6 subtests** (27 new, 157 prior). Exact baseline first 20 new 2 pass/18 red +157 prior pass/6 subtests; separately verified last seven additional stale-source cases 7/7 red, thus 25 new confirmed red and two genuine controls. Final parity rerun raw evidence identical to prior probe byte-for-byte, SHA256 `fad521a6f04afc1555282a5d4c701b713c815bafdbd287c67a76aea44582a8f5`.

Run:
`PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_nightlab_round10_modulation.py tests/test_v20_physiology.py tests/test_wave37_chemistry_configuration.py tests/test_wave38_chemistry_interference.py tests/test_wave33_integrated_integrity.py tests/test_v22_restore_chemistry_migration.py tests/test_nightlab_round09_metabolic_admission.py`

`PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python tools/probes/nightlab_round10_modulation.py`

No end-to-end speedup or G3 validation claimed.
