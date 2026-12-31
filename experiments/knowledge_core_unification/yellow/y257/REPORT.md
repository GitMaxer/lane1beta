# Y257 — completed physiology-aligned isometric transport

All three preregistered independent native seeds (21371, 21373, 21379) completed: **8,568 measured Flat ticks**, including 2,784 fit-only perturbation calibration ticks. 36 held formulation/source queries, 18 disjoint held source entities. Fixed frozen native physics, same source information and mixing dose in all non-stock arms; complete stimulus Gram and FP32 parity, exact rollback, revoked-source bypass and HKB width parity passed independently. No native learning or decoder training.

| Seed | Aligned objective / fixed | Native family beating every control |
|---|---:|---|
| 21371 | 12.68× | none |
| 21373 | 14.40× | mesh, spikes |
| 21379 | 7.18× | none |

## Mean held MSE over three seeds

| Feature | Stock | Fixed | Aligned | Reverse | Sham |
|---|---:|---:|---:|---:|---:|
| input | 0.15056498 | 0.12732144 | 0.12732144 | 0.12732144 | 0.12732144 |
| mesh | 0.15056498 | 0.15374695 | 0.14055787 | 0.15492779 | 0.15250751 |
| l5 | 0.15056498 | 0.15439129 | 0.14531809 | 0.16395693 | 0.16487280 |
| spikes | 0.15056498 | 0.15315087 | 0.14726991 | 0.15451710 | 0.15351280 |

Aligned Mesh and L5 beat every native orientation and stock in each seed; direct input remained stronger on seeds 21371 and 21379. Seed 21373 Mesh beats direct input by .00675261 absolute; spikes by only .00005916. Alignment increases local measured sensitivity and may improve native transfer relative to equally informed isometries, but no feature beats the strongest direct input on all three seeds. **Fails preregistered promotion gate.** Not a general memory retrieval or speech result; no runtime activation.

Raw results: [21371](seed21371.json), [21373](seed21373.json), [21379](seed21379.json); [independent combined audit](audit_all.json); [preregistered protocol](PROTOCOL.md).
