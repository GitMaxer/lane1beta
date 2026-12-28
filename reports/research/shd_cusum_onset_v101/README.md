# V.101: frozen cumulative onset detector on independent actual SHD, persistent-noise limit

Primary sources [Page's CUSUM](https://doi.org/10.1093/biomet/41.1-2.100), [Detection of onset of neuronal activity](https://pubmed.ncbi.nlm.nih.gov/12535762/), [Real-time neural ensemble spike change detection](https://pubmed.ncbi.nlm.nih.gov/29357468/). V100 CUSUM g←max(0,g+raw mass−.25), threshold1.5, transferred frozen parameters from actual visual event panel to actual new acoustic SHD. Not a calibrated likelihood-ratio process. Compare fixed physical, onset, event-counter, 3-confirmed, 3 consecutive mass≥.25 and CUSUM clocks, same aligned mean soft4 gate .4/.1. Fresh actual native owners2003/2011 with speaker-aware source inventory, exclude all V97 prior SHD plus V97 itself;80 accepted recordings50 stored/30 novel.900 actual native DHT writes for six clock groups,69,120 actual physical local source ticks unchanged. Same actual trajectory across detectors, fixed16/31/46 relative anchors, no backdating/true onset provided.

Controlled perturbations low .04 ×3 contiguous bins, strong .35 ×3, persistent .5 ×12 consecutive bins (one channel each, before delayed original actual stream), two-channel dropout, simple delay. Values per view50 stored/30 novel, top1/selected correct:

| Clock | Base | Delay | Low burst | Strong burst | Persistent prelude | Dropout |
|---|---:|---:|---:|---:|---:|---:|
| physical |50/50|1/0|1/0|1/0|2/0|40/13|
| onset |50/50|50/50|1/0|1/0|2/0|40/13|
| event |50/50|50/50|5/0|5/0|2/0|38/16|
| confirmed |50/50|50/50|2/0|2/0|3/0|35/18|
| mass-confirmed |50/50|50/50|50/50|2/0|3/0|35/18|
| CUSUM |50/50|50/50|50/50|50/50|1/0|32/17|

All modes zero observed wrong or novel-false, all anchors available. Cross-modal reproduction of V100 robust strong short prelude50/50 with frozen parameters, **persistent prelude defeats all clocks including CUSUM**, as expected when sustained input crosses threshold. Native identity gate abstains rather than false accepts; not strong-noise invariance. Causal occupancy/spatiotemporal evidence next, with diffuse-noise negative control and no label-specific threshold. No default, native language vote authority or population risk claim.

Reproduce: python tools/probes/deep_research_v_shd_cusum_onset.py --assets /tmp/lane-shd --prior ... (same prior sample inventories as V97 + V97) --prior-idle reports/research/idle_legendre_v77/raw.json --output-dir reports/research/shd_cusum_onset_v101. Original public SHD event bytes outside repo, raw IDs and metrics retained.
