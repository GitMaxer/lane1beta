# V.94: causal event-relative anchors repair actual native onset identity failure

Research-only. Primary context [Gradual changes in hippocampal activity support remembering order](https://pmc.ncbi.nlm.nih.gov/articles/PMC2104541/), [Hippocampal temporal context](https://pmc.ncbi.nlm.nih.gov/articles/PMC2253492/), [Scalable Event-by-event Processing of Neuromorphic Sensory Signals](https://arxiv.org/abs/2404.18508). V88 fixed absolute anchors failed onset delay even with any-phase aggregation. Derive anchor clocks using only observed prefix: physical bin index, elapsed bins since first observed nonempty input, and count of observed nonempty bins. Three fixed thresholds16/31/46. Actual native physical source trajectory executes every bin, including silence, once per view; capture real native CA3/EC/DG/context at emitted anchors. Distinct receiver for each anchor clock, three actual native episodes per stored identity. No query transform label, target or future onset used; receipt-bound actual ID catalog verified. Frozen aligned-mean soft4 score floor.4 gap.1 from V88 exploratory policy, no calibration on this panel.

Fresh actual visual N-MNIST owners1913/1931, 80 distinct recordings excluded prior V75/V79/V84/V88/V92 names/content hashes;50 stored/30 novel.450 actual native resident writes across3 clock modes,26,880 physical native source ticks (not triplicated/omitted). Base, onset delay8 bins, interior gap8 bins, two-channel dropout; all views anchor-complete.
| View | Absolute top1 / correct-wrong-novel false | Onset clock | Event clock |
|---|---:|---:|---:|
| base |50 / 50-0-0|50 / 50-0-0|50 / 50-0-0|
| onset delay |3 / 0-0-0|50 / 50-0-0|50 / 50-0-0|
| interior gap |50 / 50-0-0|50 / 50-0-0|50 / 50-0-0|
| dropout |42 / 25-0-0|42 / 25-0-0|44 / 27-0-0|

Strong matched causal timing result: onset and event clocks recover all50/50 delayed identities vs 3/50 absolute top1 and zero selected correct, while physical native ticks unchanged. Interior gap already robust in this panel (no causal advantage established), deletion remains partial. Each clock uses same75 residents per owner,3× single-anchor storage. Zero observed false accepts on limited correlated views, not statistical guarantee/natural sensor invariance. Need additional unseen modality/timing severity, onset false-positive noise and current version admission before any promotion. No native language vote authority or default modifications.

Reproduce: python tools/probes/deep_research_v_causal_anchor_clock.py --assets /tmp/lane-nmnist --classifier reports/research/nmnist_transfer_v75/raw.json --prior reports/research/nmnist_soft_transfer_v79/inventory.json --prior reports/research/nmnist_selective_calibration_v84/inventory.json --prior reports/research/temporal_anchor_identity_v88/inventory.json --prior reports/research/visual_severe_reserve_v92/inventory.json --output-dir reports/research/causal_anchor_clock_v94. Unit test test_research_causal_anchor_clock.py passed.
