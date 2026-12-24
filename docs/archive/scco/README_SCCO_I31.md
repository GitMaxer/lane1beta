# Ziwago SCCO I-31 — Context-Preserving Recovery

Additive research branch over I-30. No production host modules changed. This experiment separates physical observation time from a virtual origin-coordinate representation. It does NOT insert a spike into the physical past, run a second host clock, infer a missing sensory cue autonomously, or update physical SEM. A repeated sensory response is a hypothesis about earlier content, not a verified historical event.

## Mechanism

`ziwago/scco/context_recovery.py`: `OriginTrace.seal` takes one completed episode with binary events, prior last-event indices and explicit segment offsets. Default bounds: 96 frames, width up to 4096, at most eight nonoverlapping segments of <=12 frames; actual 192 ports and two 12-frame segments. Immutable bytes hold events and int64 prior indices. `recover` verifies episode, slot, later observation timestamp, exact length and binary content. It returns an isolated age representation at the original decision boundary, source digest, origin and observation timestamps, and added-event count. Union retains all observed original events; replacement is a diagnostic control. No writes to original memory, live bank, chemistry or clock. The driver attests provenance and correspondence; the digest is not authentication. Relative frame offset within a repeated cue is assumed comparable, not demonstrated. There is no autonomous receipt lifecycle, persistent identity, separate simulation of neuron dynamics, or physical replay cancellation. The object can be reused for diagnostic candidate queries; an external budget is necessary for physical actions.

The age features use the same (12,36,96) bands and frozen diagnostic head as I-30. The original boundary is kept fixed; the physical-repeat control reads at the later physical boundary. A wrong-slot control compares identical recall events at the same virtual decision boundary, but wrong origin slot. Neither union nor replacement proves the truth of hypothetical past spikes. A reconstruction alone consumes CPU work and memory but no new host ticks; physical repeat to obtain its evidence costs 12 host ticks. No ATP cost assigned to reconstruction. Stored byte payload in actual experiment: 13,056–17,664 bytes per episode; worst case for 192 ports and 96 frames 19,968 bytes, excluding metadata and temporary arrays. One episode per trace, no persistent archive service.

## Controlled result

120 independent synthetic A/B orders with varying gaps 24/36/48 ticks. Remove first cue events artificially, provide exact removed events as recall. Fixed age-band order rule: original 120/120; missing abstains 120/120; append at physical end yields opposite order 0/120; wrong origin yields tied ages, abstains 120/120; correct origin gives 120/120 and exact original representation. Optimistic observation-loss control, not a physiological result, no learned decoder in this control.

## Actual host experiment

`capture_context_31.py`: new seeds 8903/9001 fit, 9103/9203 held. Same reduced 3x64 CPU host, route lock, calcium mode, no native learning/replay, schedule and frozen diagnostic readout construction from I-30. After 32 initial examples, 12 anchor repetitions, requested sleep and 12 further anchor repetitions, test 12 independently scheduled examples per seed (unseen gaps 24/36). Every primary decision seals the original spike trace and prior recency. Matched branches from exact same runtime + bank state: first cue repeat, second cue repeat, equal-length zero input. Each costs 12 physical ticks. For each repeat compare physical endpoint, union at correct origin, union at wrong origin, replacement at correct origin. Reconstruction has no effect on physical state. Each branch is rolled back; original primary trajectory continues. All 48 primary and 144 alternate windows awake, all seeds woke after 3000 sleep ticks.

27,984 executed ticks; 26,256 committed primary trajectory ticks, 1,728 alternative branch ticks. 192 exact restores of whole runtime and bank. 416 endpoint age arrays independently checked by inherited Trial. 288 virtual age arrays checked by sequential independent oracle; 96 before/after checks confirm no change to physical runtime or live bank due to reconstruction. Analysis repeated exactly from recorded per-episode predictions and diagnostic counts; full raw spike arrays were not saved, so this is not offline bitwise replay of all physical events. Rerunning capture recomputes them.

Held results (24 tasks; all awake):

| Method | Correct | Repairs | Spoiled | Extra ticks | NLL | Mean cost |
|---|---:|---:|---:|---:|---:|---:|
| Accept | 22 | 0 | 0 | 0 | .192996 | .083333 |
| Quiet | 22 | 1 | 1 | 288 | .332909 | .107333 |
| Physical first | 15 | 1 | 8 | 288 | .766033 | .399000 |
| Origin first | 22 | 0 | 0 | 288 | .218946 | .107333 |
| Wrong first | 20 | 1 | 3 | 288 | .518982 | .190667 |
| Replace first | 22 | 0 | 0 | 288 | .218650 | .107333 |
| Physical second | 23 | 1 | 0 | 288 | .253717 | .065667 |
| Origin second | 23 | 1 | 0 | 288 | .141447 | .065667 |
| Wrong second | 20 | 0 | 2 | 288 | .303120 | .190667 |
| Replace second | 23 | 1 | 0 | 288 | .167350 | .065667 |
| Origin policy | 22 | 0 | 0 | 0 | .192996 | .083333 |
| Physical policy | 22 | 0 | 0 | 24 | .214143 | .085333 |

Cost from I-30 error 1, abstain .35, tick .002; not ATP, excludes virtual array work. Fit policies from 24 completed fit outcomes with inherited seven telemetry features and ridge8, same release gate >=.20 and 72 tick cap per held seed. Full action disabled; policy chooses accept, repeat first, repeat second, abstain without held labels. Origin policy accepts all 24, physical policy chooses two first repeats, rest accept; no learned benefit. The first-repeat advantage over physical is driven by seed 9103 (4/12 physical vs 12/12 origin); seed 9203 has 11/12 physical vs 10/12 origin, so not uniform. Second correct-origin union has same correct count as physical but lower NLL on both seeds. Original baseline is already 22/24. This is diagnostic branch comparison, NOT continuous committed recovery. No new autonomous policy benefit, SEM or language result. The origin-position control supports temporal context, but physical vs virtual also differs in age reference horizon; not an isolated physiological causal claim. All recovered representations remain virtual.

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python capture_context_31.py
python analyze_context_31.py
python analyze_context_31.py --verify
python -m unittest discover -s tests -v
```

207 tests passed. No user corpus is used or redistributed. Future work: sparse event receipts with source/context/generation identity, acquisition of correspondence reliability from prior committed examples, context-gated union with confidence and bounded retention; compare matched virtual age reference and truly continuous prospective actions. Do not equate exact recovery of artificially removed events with autonomous reconstruction of real past neural events.
