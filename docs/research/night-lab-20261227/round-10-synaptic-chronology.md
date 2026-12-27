# Round 10 — Historical apical credit and presynaptic trace chronology

**Pinned source:** `801dbae4789897b401818626866c82b080418c0c`. Read-only diagnostic/evidence/tests only. No `ziwago/`, trainer, checkpoint, main, physics, learning rule, or GPU changes.

## Native chronology discrepancy

`SpikingLanguageLoop._learn_token` routes each temporal credit row to `Column.inject_apical_error(..., tick_id=frame.tick_id)`. The column resolves bounded physical receipt identity, recorded FF/FB/REC inputs, postspikes, PDSR transmission gates, SST and historical branch evidence. Existing Wave35 tests correctly verify historical dendritic/SST evidence. But local `GenesisSynapse.learn` then forms its immediate supervised coincidence from

```
x_trace_batch = 0.6 * historical_event_batch + 0.4 * self.z_pre
hom_coinc = mean_batch((error * BCM_gate * historical_post_gate) outer
                       (x_trace_batch * historical_pre_gate)) * structural_mask
eligibility += hom_coinc * (0.5 + 0.5 * ACh)
```

The current `self.z_pre` is the mutable physical trace at the time teaching is executed, not a component of the tick-stamped exposure receipt. Future events can therefore affect the **immediate supervised coincidence** addressed to an earlier exposure, independently of the legitimate delayed phasic-DA term. This is a distinction between the currently accumulated eligibility reservoir and an exposure-time instantaneous coincidence: the latter cannot assume a later physical trace was available during the earlier event.

Actual CPU witness, native 2×32 MoE, 8 FF afferents, explicit physical chemistry clock, controlled initial soma to elicit real events, learning suppressed on the capture ticks and explicit DA=0 for the isolated historical teacher. Tick 1 has real zone-0 spikes (32), real historical FF source feature 0 = 1, feature 1 = 0, and recorded exposure pretrace [1,0,…]. The next **actual** tick changes the mutable physical trace. Two exact cloned column states from the same end-of-dwell anchor receive the same historical teacher. In the isolated control only FF `z_pre` is temporarily replaced by the observed exposure value for the call, then restored; no source owner is changed. The actual error is identical in both clones. All other current synaptic state, current BCM/chemical factors and prior historical PDSR/branch receipts are retained. The independent outer-product oracle verifies the actual immediate eligibility deltas in both clones.

### Actual observations

A first independently executed native witness (MoE seed 42, process torch seed 123) yielded:

| Prior physical gate | Tick 2 FF input | Actual historical eligibility L1 on feature 0 | Exposure-pretrace control L1 | Feature 1 actual/control L1 |
|---|---|---:|---:|---:|
| PDSR (default) | repeat feature 0 = 1 | 8.29129791 | 6.00604677 | 0 / 0 |
| PDSR (default) | repeat feature 0 = 3 | 13.09613705 | 6.00604677 | 0 / 0 |
| PDSR (default) | novel feature 1 = 1 | 5.88887978 | 6.00604677 | 0 / 0 |
| Dense supported path | novel feature 1 = 1 | 5.88887978 | 6.00604677 | 2.40241838 / 0 |

First historical Mesh final-source zone-0 population count 21. In the ordinary repeat-one case, the actual z_pre0 at the second tick is 1.95122945 vs 1 on the exposure. Hence actual immediate historical eligibility is larger by **38.05%**, exactly the expected factor `(.6+.4*1.95122945)/(.6+.4*1)`. The repeated-afferent case needs no large event and is especially relevant to a token dwell with repeated afferent input. The novel case shows an important negative control: default PDSR's historical feature gate correctly blocks a future-only coordinate; it does not prevent amplification or decay of the old trace on a previously admitted feature. In the supported non-PDSR path, new immediate eligibility is actually assigned to a source that did not occur at all in the historical exposure.

This does not prove a global negative/positive learning effect, a G3 defect magnitude, or incorrect biological eligibility regulation. It is an actual code-level and native-owner difference between the selected physical exposure and the trace consumed by its immediate supervised term. Existing deliberate delayed DA eligibility is not being removed or conflated with this term. The control is not a proposed full causal training algorithm.

## Why this remains diagnostic

A faithful correction requires a declared learning policy and new compact versioned exposure receipt containing the actual FF/FB/REC pretraces after the owning physical clock. The current bounded receipt has no such data; recovering it by reversing later FP32 exponential updates is non-injective, and dormant/missing ticks cannot be fabricated. Merely using the historical raw input instead of the recorded exposure trace would discard intended prior context and change the scientific law. Injecting transient process-local unversioned caches would weaken rollback identity.

A subsequent controlled design could capture compact `("pretrace-credit-v1", tick_id, z_pre_ff, z_pre_fb, z_pre_rec)` under an explicit supervised-credit capture contract, validate shapes/dtype/device/event identity, and apply an exposure-time override **only** to the immediate historical supervised coincidence, leaving the current delayed phasic-DA reservoir and existing physical clocks intact. Old receipts missing the new evidence should report unavailable/abstain under strict mode, never guess from current caches. At 64 afferents and 1024 FB/REC coordinates, three FP32 vectors are ~8.4 KiB per active-zone tick before accounting for ownership/copy overhead; actual G3 memory and time must be measured. Native full-width/causal parity and held-out transfer must precede enabling this policy. Current BCM and chemical credit-delivery timing are held fixed here and require their own investigation.

## Verification and reproducibility

Final targeted CPU gate: **153 passed, 1 pre-existing pytest deprecation warning in 90.96s** (14 new cases). The saved quick evidence `round-10-synaptic-chronology-evidence.json` independently reproduces five matched native clone witnesses at MoE seed123: previous zone0 spikes32, Mesh final-source count29. Default repeated-one actual/control eligibility L1 8.2919197083/6.0064969063 (same +38.05% ratio); high repeat 13.0971202850/6.0064969063; dense novel future-only feature1 2.4025990963/0; current-tick control equal 6.0064969063/6.0064969063. All five independent oracle maximum errors exactly zero, source runtime SHA exact before/after. **12/12** ordinary genuine Integrated physical state/output hashes matched with versus without observer (3×64 CPU, seeded 11, transition through training and sleep). The more extensive witness seed/dispatch/negative controls are also included in the targeted tests.


```bash
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python \
  tools/probes/nightlab_round10_historical_pretrace.py --quick --parity
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_nightlab_10_historical_pretrace.py tests/test_wave35_historical_dendritic_credit.py \
  tests/test_v20_cortical_clock.py tests/test_wave40_physics_event_admission.py
```

The probe separately tests genuinely current (nonhistorical) teaching, default PDSR negative control, dense future-only control, and actual ordinary Integrated observer/raw-state parity; stale, unexposed, forged and overwritten exposure receipts fail closed before clone teaching. The diagnostic preserves the exact raw source-owner state and torch RNG after comparing cloned local learning paths. No runtime owner schema or production source changed.

**E/I/C/R (0–5): 5/4/2/0 = 16** (2E+2I−C−2R). Strong actual physical exposure and actual local eligibility evidence at a common repeated-input amplitude; potentially high relevance for native time-resolved supervised diagnosis but quantitative G3 impact remains unmeasured. Diagnostic only.
