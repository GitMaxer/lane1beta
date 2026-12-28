# V.106: actual cross-modal temporal novelty evidence repairs persistent correlated onset

Primary conceptual context [Event-based background activity denoising with correlation](https://pubmed.ncbi.nlm.nih.gov/35196224/), [Page CUSUM](https://doi.org/10.1093/biomet/41.1-2.100), V103 overlap detector. Research-only fixed engineering extension. V103 repeated-channel overlap restored rotating diffuse prelude but persistent same-four-channel correlated prelude defeated it. New evidence is raw temporal novelty: sum absolute mass change on currently active channels also seen during last two bins, times min(1,active count/4), then same causal CUSUM drift.25 threshold1.5. Uses raw pre-gain vector/current previous vector only, no true onset, label/lookahead or backdating. Fixed rather than learned threshold; negative control includes jittered persistent diffuse prelude (same 4 channels with independently varied amplitude .4–.6 per bin).

Fresh actual N-MNIST/SHD source identities excluded V103 and all prior known source IDs, 4 source/receiver seeds2053/2063 visual,2069/2081 acoustic,120 recordings,80 stored/40 novel,720 actual native DHT writes for3 clock modes×3 anchors.86,400 actual physical source ticks unchanged. Same native trajectory across detector modes, fixed16/31/46 anchors and frozen aligned mean soft4 gate .4/.1. Base/delay, rotating diffuse, fixed diffuse, jittered diffuse, two-channel deletion. Per modality/view40 known/20 novel; entries top1/selected correct:

| Modality/clock | Base | Delay | Rotating | Fixed | Jittered | Dropout |
|---|---:|---:|---:|---:|---:|---:|
| vision raw CUSUM |40/40|40/40|2/0|2/0|1/0|27/18|
| vision overlap |40/40|40/40|36/35|1/0|1/0|32/20|
| vision novelty overlap |40/40|40/40|37/36|39/39|32/31|27/18|
| sound raw CUSUM |40/40|40/40|5/0|5/0|3/0|31/15|
| sound overlap |40/40|40/40|40/40|1/0|1/0|35/17|
| sound novelty overlap |40/40|40/40|34/34|38/37|33/31|34/19|

Novelty evidence materially improves both fixed and jittered correlated prelude in two actual modalities, rotates less robust than previous overlap on sound, and deletion not solved. All observed wrong/novel false zero in this panel (correlated views, limited sample count); no risk guarantee. V103 had repeated sound false novel under overlap, so independent prospective reserve and calibration required before promotion. Need actual realistic background streams (synthetic prelude here), varied duration/strength, and current native lifecycle gate verification. Native physical clocks and candidate IDs untouched; no default activation.

Reproduce: python tools/probes/deep_research_v_novel_evidence_clock.py --vision /tmp/lane-nmnist --sound /tmp/lane-shd --classifier reports/research/nmnist_transfer_v75/raw.json --visual-prior ... --sound-prior ... --prior-idle reports/research/idle_legendre_v77/raw.json --prior-cross reports/research/spatial_evidence_clock_v103/inventory.json --output-dir reports/research/novel_evidence_clock_v106. Unit tests test_research_spatial_evidence_clock.py 3 passed.
