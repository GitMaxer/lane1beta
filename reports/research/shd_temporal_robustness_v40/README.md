# V40 — actual public event-data chronology and controlled temporal corruption

Started 01:58 UTC, first test/run completed ~02:02 UTC (2026-12-28).
[Yu et al., Beyond Rate Coding](https://arxiv.org/abs/2507.16043v3)
uses reversal to separate directional timing codes from rate and
interval cues. [Event-based delay learning](https://www.nature.com/articles/s41467-025-65394-8)
motivates flexible delay memory. This is a new detached probe, not
a reproduction of either trained SNN or full SHD benchmark.

Official public SHA-pinned SHD, 200 train/100 unseen-speaker test
samples, all disjoint from both V39 inventories. Same official
two unseen speakers; not a new speaker population. 120×32 fixed
binned counts as V39, no cropped events. Three equal length
actual native local trajectories per record: original, cyclic
roll +12 bins (120 ms of source data, wrap seam is a perturbation
not ordinary onset delay), complete temporal reversal. Per-channel
bin multiset and chronologically constant bag computed bit-exact.
Only training speaker folds choose ridge and normalization.
Augmentation doubles training examples with their shifted versions;
no reversal training, no test adaptation. Every stream restored to
same native state, actual native EC clocks and exact recurrence
verified at every tick.

Detached classifier correct /100 each condition:
| arm | clean fit: clean/shift/reverse | shift-augmented fit: clean/shift/reverse |
|---|---:|---:|
| native Laplace | 46 / 36 / 6 | 41 / 43 / 10 |
| antisymmetric V17 | 50 / 41 / 5 | 52 / 48 / 5 |
| bag | 43 / 43 / 43 | 40 / 40 / 40 |
| fixed 8-zone time histogram | 51 / 17 / 9 | 54 / 52 / 6 |

Native and order-sensitive candidates lose substantially under
reversal; the bag is invariant. Shift augmentation strongly improves
histogram shift robustness (17→52) and anti (41→48), but native
clean accuracy drops (46→41), bag calibration changes due duplicated
train examples. The augmented histogram remains strongest on this
panel, so no claimed unique anti advantage. This tests actual temporal
sensitivity, not causally verified language fluency. All four outputs
256 FP32 slots but whole-owner costs differ. Raw results/calibration
and sample hashes included. **108,000 actual native local ticks,
2,414,647 unique input spike events, 7,243,941 event presentations**;
three focused tests passed. No native tick skipped, no default
activation, no private data. Next examine true onset silence (no wrap)
and mixed event/physical clocks.
