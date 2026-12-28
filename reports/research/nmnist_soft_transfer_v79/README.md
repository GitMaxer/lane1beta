# V.79: frozen native soft DHT and gain transfer to actual visual events

Research-only direct external-modality test of V56: same gain perturbations, native receiver admission receipt, strict native/full agreement V49, and soft radius4/radius2 agreement V54 (floor .3, margin .1), unchanged thresholds. Background sources: [N-MNIST dataset](https://www.garrickorchard.com/datasets/n-mnist), [Orchard et al. 2015](https://doi.org/10.3389/fnins.2015.00437), [DHT exact/soft research V53–56](../shd_soft_transfer_v56/README.md). No training on the V79 test labels or retuning.

120 actual N-MNIST train recordings fresh names and content digests excluding V75 and each other; seed1709/1721, 80 distinct stored identities and 40 unstored. This is episodic identity/novelty, not class accuracy. 160 actual native DHT writes for raw/fast gain receivers; 80,640 native source local physical ticks; 3,907,322 source event presentations (26,719 removed in unique two-channel deletion views, 53,438 across both arms). No capture refusals. Native CA3 unique codes 30/28 raw and31/29 fast among40 residents per seed, so multimodal identity verification remains relevant. Actual current native read-window receipt checked. No native language gate or score authority.

Each row 80 stored,40 novel:
| View/mode | strict top1 | soft4 top1 | strict V49 correct/wrong/novel false | frozen V54 soft correct/wrong/novel false |
|---|---:|---:|---:|---:|
|base/raw|80|80|80/0/0|80/0/1|
|base/fast|80|80|80/0/0|80/0/0|
|late/raw|20|66|0/0/0|24/4/3|
|late/fast|54|77|6/0/0|67/1/0|
|fluctuating/raw|22|58|0/0/0|17/4/1|
|fluctuating/fast|54|79|2/0/0|61/0/0|
|dropout/raw|31|44|13/0/0|30/1/3|
|dropout/fast|29|33|10/0/0|27/1/0|

Replicates V56 qualitative gain/soft benefit across a **new actual modality**: fast+soft top1 77/80 late and79/80 fluctuating. The frozen soft gate still admits wrong identities (late/fast 1, dropout/fast 1) and some raw novel identities; not releasable. Strict gate protects observed negatives but low perturbed coverage. Separate modality-specific independent calibration/reserve, owner-bound gating and stronger deletion invariance needed. No full N-MNIST benchmark, energy or cross-modal semantic claim, no default activation.

Reproduce `python tools/probes/deep_research_v_nmnist_soft_transfer.py --assets /tmp/lane-nmnist --prior reports/research/nmnist_transfer_v75/raw.json --output-dir reports/research/nmnist_soft_transfer_v79`. Source bytes remain outside repo; raw identities and aggregate receipts included.
