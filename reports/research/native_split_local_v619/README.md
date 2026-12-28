# V619 – Native local STOP/CONTINUE consolidation

Research-only, no release authorization. Seed 6091; GPT-2 BPE vocabulary 50,257, small native 516-dimensional projector. A starts from the actual acquired V609 training-only bounded fit (12/12 retained open-role heldout); B is six new source observations stored in native hippocampus (51 physical ticks, no spiking writes, original projector exactly unchanged; 0/18 pre-B). No fit to B is used by either local arm. Both arms restore the identical post-B owner state and preserve the source inventory/payload. Representation and mesh-synapse updates are disabled equally; native physical prediction, credit and neuromodulation remain actual. No inference-time target routing or answer correction.

Four fixed B replay waves, followed by one mixed wave of six A, six B and ten supervised refusal lessons. U is 12 disjoint heldout unknown-source and ambiguous-role inputs, six each, graded only on exact completed "I don't know.", never on empty output. At each stage evaluate all A/B/U prompt variants in native generation, restoring the state; teacher input sets and evaluation input sets are disjoint.

| Arm | Stage | A /12 | B /18 | U /12 | Cumulative replay ticks | Scored token credit | Local changed-column slots |
|---|---|---:|---:|---:|---:|---:|---:|
| Stock | B1 | 0 | 0 | 0 | 66 | 12 | dense |
| Stock | B4 | 0 | 0 | 0 | 225 | 51 | dense |
| Stock | mixed | 0 | 0 | 0 | 545 | 137 | dense |
| Split | B1 | 8 | 0 | 0 | 66 | 12 | 14 |
| Split | B4 | 12 | 10 | 0 | 231 | 51 | 42 |
| Split | mixed | 8 | 1 | 5 | 536 | 137 | 113 |

All 126 stock evaluations (42 per stage) immediately emitted learned EOS on eventful decisions; this is failure, not abstention. Split B4 produced ten exact B, seven nonempty wrong B and one eventful immediate EOS; all U wrong nonempty. Split mixed produced five exact refusals but damaged known-answer performance: A dropped 12→8, B 10→1. Consequently refusal integration fails retention and should not be enabled. For split final, 50,238 unsupported columns exactly match original, source digest unchanged, anchor restoration verified. At B4 stock traverses 51 × 50,257 = 2,563,107 logical dense column update slots versus 42 local changed-column slots; not actual runtime/energy measurements, and full vocabulary prediction remains necessary.

The A training-only feature archive has 26 × 516 float32 rows, validated against actual per-event receipts and pinned archive hash. Raw JSON includes complete outputs, scoring events, physical ticks and arm restoration checks. See `../native_local_stop_continue_20261228/RESEARCH_NOTES.md` for the mathematical background and accompanying phases.
