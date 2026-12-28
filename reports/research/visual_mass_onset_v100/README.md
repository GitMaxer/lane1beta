# V.100: causal raw mass qualification and CUSUM fix harder visual false onset

Primary sources [Page, Continuous Inspection Schemes (1954)](https://doi.org/10.1093/biomet/41.1-2.100), [Detection of onset of neuronal activity](https://pubmed.ncbi.nlm.nih.gov/12535762/), [Real-time neural ensemble spike change detection](https://pmc.ncbi.nlm.nih.gov/articles/PMC5966736/). Engineering CUSUM-inspired statistic on raw binned sensor mass, not a fully specified probabilistic likelihood ratio or biological detector.

V97 confirmed-onset three consecutive eventful bins repairs isolated prelude but may itself trigger on a three-bin false burst. Test actual new visual N-MNIST native source recordings excluding V75/V79/V84/V88/V92/V94. 80 accepted identities,50 known/30 novel, 2 fresh seeds1997/1999. Six receiver clock modes ×3 actual anchors per stored identity =900 native DHT writes,33,600 actual source physical ticks (same source timeline for all clocks). Existing physical/onset/event, confirmed-onset, raw mass-qualified onset (3 consecutive bins with pre-normalization sensor mass≥.25), and new causal CUSUM g←max(0,g+raw_mass−.25), signal when g≥1.5, no backdating. Same anchor offsets16/31/46, actual current owner identities; fixed .4/.1 aligned mean soft4 gate. No future, target, or perturbation identity in onset decision. Low prelude3 contiguous bins .04 in three predetermined channels, strong .35; same 8-bin delay and time budget. Explicit synthetic corruption, actual original sensor events preserved. Raw mass read before causal normalization (which otherwise amplifies low input).

Per view50 stored/30 novel, values top1/selected correct:
| Clock | Base | Plain delay | Low burst | Strong burst | 2-channel deletion |
|---|---:|---:|---:|---:|---:|
| physical |50/50|4/0|4/0|4/0|41/20|
| onset |50/50|50/50|4/0|4/0|41/21|
| event count |50/50|50/50|6/0|6/0|42/21|
| confirmed onset |50/50|50/50|3/0|3/0|37/17|
| raw mass onset |50/50|50/50|50/50|3/0|37/18|
| CUSUM |50/50|50/50|50/50|50/50|36/22|

All modes zero observed wrong or novel-false selections in this small correlated panel; all anchors available. **CUSUM restores 50/50 actual strong three-bin false-onset identities**, unlike confirmed/nonempty or fixed-mass-only qualification. Evidence drains before real event sequence, so timing recovers without skipping physical native clocks. Not a guarantee under persistent strong noise (next V101) or arbitrary modality/input scale. Both controllers fixed predeclared parameters, no post-test fit. Original first probe attempt stopped on raw variable-shadow error; only corrected complete runs included in counts. Unit tests test_research_mass_qualified_onset.py and test_research_cusum_onset_clock.py 4 passed. No native language authority or default activation.

Reproduce: python tools/probes/deep_research_v_visual_mass_onset.py --assets /tmp/lane-nmnist --classifier reports/research/nmnist_transfer_v75/raw.json --prior ... (identity inventories V79,V84,V88,V92,V94) --output-dir reports/research/visual_mass_onset_v100.
