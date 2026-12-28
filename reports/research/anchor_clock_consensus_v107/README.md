# V.107: clock-consensus selective calibration and independent cross-modal reserve

Primary context [Selective Classification](https://proceedings.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html), [Learn then Test](https://arxiv.org/abs/2110.01052). V106 actual novel-overlap restores correlated prelude; V103 had novel false positives. Treat V106 observed complete panel explicitly as retrospective calibration (not independent discovery/validation), apply 440 predetermined grid alternatives over score floor/gap and three individual clocks or nonconflicting/multiple clock agreement. Match actual source identity maps across same query view, only rank/current valid complete anchor receipt, never inject ID. Fit zero observed calibration wrong/novel false, optimize coverage. Frozen chosen policy "unanimous nonempty" (any accepted clocks must agree, singleton allowed), floor.35 gap.075,434 correct/480 known views,0 observed wrong/novel false. Freeze before any new reserve acquisition.

New actual visual+SHD native source/receiver owners2083/2087 visual,2089/2099 acoustic;120 fresh recordings excluded prior V103/V106 and all earlier recorded source IDs/content,80 known/40 novel,720 actual native DHT resident writes,86,400 actual physical source ticks. Same controlled base/delay/rotating/fixed/jittered diffuse/dropout views, all thresholds unchanged.
| Reserve policy | Correct known /480 | Wrong known | Novel false /240 |
|---|---:|---:|---:|
| frozen clock agreement |428|0|1|
| prior novelty overlap .4/.1 |407|0|0|
| prior overlap .4/.1 |267|0|0|
| prior raw CUSUM .4/.1 |192|0|0|

Frozen agreement higher coverage but one actual acoustic dropout novel false acceptance, so zero-false calibration does **not** transfer. Prior individual novelty policy retained zero observed false and substantial coverage, but still small independent owners/correlated transformations; no population-risk claim or native authority. Candidate agreement with singleton allowed not release-worthy. Future test stronger conservative thresholds after independent calibration, explicit novelty source identity verification, no retrospective retuning on this reserve. 428 correct includes base/delay 160/160, fixed71/80, jittered64/80, rotating77/80, dropout56/80. No live default activation.

Reproduce: python tools/probes/deep_research_v_anchor_clock_calibration.py --vision /tmp/lane-nmnist --sound /tmp/lane-shd --classifier reports/research/nmnist_transfer_v75/raw.json --visual-prior ... --sound-prior ... --prior-idle reports/research/idle_legendre_v77/raw.json --prior-cross reports/research/spatial_evidence_clock_v103/inventory.json --prior-cross reports/research/novel_evidence_clock_v106/inventory.json --calibration reports/research/novel_evidence_clock_v106/rows.jsonl --output-dir reports/research/anchor_clock_consensus_v107. Unit tests test_research_anchor_clock_consensus.py 2 passed.
