# V.103: actual cross-modal occupancy and causal repeated-channel evidence onset

Primary sources [Low Cost and Latency Event Camera Background Activity Denoising](https://pubmed.ncbi.nlm.nih.gov/35196224/), [Design of a Spatiotemporal Correlation Filter for Event-based Sensors](https://www.research-collection.ethz.ch/entities/publication/562e927a-b9fd-49d6-81d9-cd0c31564f00), [Page CUSUM](https://doi.org/10.1093/biomet/41.1-2.100). Engineering detector on pooled raw sensor channels, not a sensor-chip/filter paper reproduction. V101 cumulative raw mass could not reject a persistent false prelude. New causal occupancy evidence = mass × min(1, occupied_channels/4); repeated-channel evidence uses mass in channels active in either previous two actual bins before weighting. Same CUSUM drift .25 threshold1.5, no tune, no future input or backdating.

Fresh actual source identities on both N-MNIST vision and SHD acoustic event archives, excluding V75/V79/V84/V88/V92/V94/V100 and V39–V56/V74/V77/V97/V101 respectively. Four fresh native source/receiver seeds2017/2027 vision,2029/2039 sound. 120 distinct accepted recordings,80 stored/40 novel;720 actual native DHT writes for3 clock modes and3 anchor phases (60 resident addresses per receiver/owner);86,400 actual native physical source ticks. Identical causal raw input and actual physical trajectory observed by all clocks. Predeclared16/31/46 relative anchors, same fixed aligned-mean soft4 .4/.1. Base and simple onset delay, persistent artificial prelude12×single channel .5, rotating diffuse12×4 channels .5 with disjoint channel sets in past two bins, fixed diffuse12×same4 channels .5, two-channel dropout. These explicitly test detector assumptions, not natural noise benchmark.

Per modality/view40 known/20 novel; entries top1/selected correct:
| Modality/clock | Base | Delay | Single prelude | Rotating diffuse | Fixed diffuse | Dropout |
|---|---:|---:|---:|---:|---:|---:|
| vision raw CUSUM |40/40|40/40|1/0|2/0|2/0|30/19|
| vision occupancy |40/40|40/40|40/40|3/0|3/0|29/18|
| vision overlap |40/40|40/40|39/39|37/37|3/0|32/16|
| sound raw CUSUM |40/40|40/40|4/0|4/0|3/0|28/13|
| sound occupancy |40/40|40/40|40/40|2/0|1/0|26/12|
| sound overlap |40/40|40/40|40/40|37/36|3/0|27/11|

Occupancy recovers both modalities' persistent single-channel prelude40/40. Causal repeated-channel evidence largely restores rotating diffuse (37/40 vision,36/40 sound selected), where raw and occupancy fail. **Fixed diffuse correlated prelude remains a hard failure**: all zero correct selections. Sound overlap also admits one novel recording across base, delay, single and rotating views (correlated false accepts); zero observed wrong, other modes no novel false observed. No risk guarantee, no blind promotion. Need novel/multi-view agreement plus realistic spatial topology and independent correlated-background negative controls. Physical clocks never skipped; store cost 3× anchors plus explicit extra receivers for experiment. No production change.

Reproduction: python tools/probes/deep_research_v_spatial_evidence_clock.py --vision /tmp/lane-nmnist --sound /tmp/lane-shd --classifier reports/research/nmnist_transfer_v75/raw.json --visual-prior ... --sound-prior ... --prior-idle reports/research/idle_legendre_v77/raw.json --output-dir reports/research/spatial_evidence_clock_v103. Use prior inventories from previous paragraphs. Unit tests test_research_spatial_evidence_clock.py 2 passed.
