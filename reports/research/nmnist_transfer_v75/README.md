# V.75: new public visual-event modality, N-MNIST

Research-only. Primary source: Orchard et al., [Converting Static Image Datasets to Spiking Neuromorphic Datasets Using Saccades](https://doi.org/10.3389/fnins.2015.00437), Frontiers in Neuroscience 2015; [author's dataset](https://www.garrickorchard.com/datasets/n-mnist), CC BY-SA 4.0, [Mendeley accession](https://doi.org/10.17632/468j46mzdv.1). Author notes this is a legacy digit dataset, useful for pilot work; not contemporary natural scenes. Secondary implementation cross-check: [Tonic N-MNIST loader](https://github.com/neuromorphs/tonic/blob/develop/tonic/datasets/nmnist.py) and [sensor decoder](https://github.com/neuromorphs/tonic/blob/develop/tonic/io.py). Event-vision SSM context: [State Space Models for Event Cameras](https://openaccess.thecvf.com/content/CVPR2024/html/Zubic_State_Space_Models_for_Event_Cameras_CVPR_2024_paper.html), CVPR 2024.

Both official archives acquired from the author's public Google Drive folder after Mendeley returned 403; MD5 matched Tonic manifest. Full ZIP hashes (not uploaded to repository):
- Train.zip: MD5 20959b8e626244a1b502305a9e6e2031, SHA256 1a54ee392a5e5082a0bef52911cd9211f63b950a4905ccd8890553804d3335f9 (60,000 recordings).
- Test.zip: MD5 69ca8762b2fe404d9b9bad1103e97832, SHA256 6ecfd5d85dbb49a631961d8dc3101871c5be53e645004ee34064f6557d169f09 (10,000 recordings).

Actual 40-bit sensor bytes decoded to x, y, polarity, microsecond timestamps, including explicit overflow handling, chronology and bounds checks. No frame or image reconstruction. Fixed 4×4 spatial bins ×2 polarity =32 EC channels, 72 bins ×5ms source time, log1p(count)/4. Count conservation before scalar encoding; no learned preprocessing. Balanced 120 train/60 official test, seed1657, no duplicate recording contents; class-stratified 3-fold train-only CV. 780,543 unique sensor events, 2,341,629 event presentations, 51,840 actual native local hippocampal ticks. Base/onset 24-bin delay/interior 12-bin gap, same 96 physical-tick duration and identical eventful order; actual native owner reset and recurrence checks. Readout trained separately on N-MNIST, not SHD weights; this is **mechanism transfer**, not a zero-shot modality transfer.

| Memory / training | Base /60 | Onset /60 | Gap /60 |
|---|---:|---:|---:|
| Native Laplace clean |44|15|29|
| Native Laplace augmented |42|41|42|
| Antisymmetric clean |41|15|16|
| Antisymmetric augmented |44|43|44|
| Event-only clean |45|45|45|
| Event-only augmented |45|45|45|
| Legendre144 clean |46|3|38|
| Legendre144 augmented |42|44|42|
| Legendre72 clean |48|0|7|
| Legendre72 augmented |43|47|19|
| Histogram clean |54|11|28|
| Histogram augmented |50|50|40|

Unlike SHD V74, event-only achieves highest worst-view count (45 vs 43 antisymmetric, 42 long Legendre/native, 40 histogram). Histogram highest clean count but sensitive to a gap. Long LMU augmented trades clean accuracy for robustness; short window remains fragile. No single universally best state bank. Need independently seeded and larger modality-specific controls; no full official benchmark, energy, or whole-organism vision claim. Dataset archives stay outside repository; raw contains hashes, recording IDs, class labels and prediction receipts only.

Reproduce `python tools/probes/deep_research_v_nmnist_transfer.py --assets /tmp/lane-nmnist --output-dir reports/research/nmnist_transfer_v75`. Unit tests `tests/test_research_nmnist_events.py` 2 passed. No runtime activation.
