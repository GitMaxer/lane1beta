# V39 — actual public SHD event data on native memory, official speaker-disjoint subsets

Started ~01:52 UTC. Primary dataset [Zenke Lab SHD/SSC](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/),
Cramer, Stradmann, Schemmel & Zenke, [Heidelberg Spiking Datasets](https://arxiv.org/abs/1910.07407)
(IEEE TNNLS DOI 10.1109/TNNLS.2020.3044364, data CC BY 4.0).
[NeuroBench](https://arxiv.org/abs/2304.04640) and [harness](https://github.com/NeuroBench/neurobench)
motivate explicit correctness and cost; this is a **subset pilot**,
not the full SHD or NeuroBench leaderboard. No model weights, raw
audio, speaker demographic fields, private data, or output synthesis.
Only official public spike times/unit IDs/labels and anonymous
speaker IDs read. Actual auditory spikes produced by artificial
cochlea from human spoken digits, not biological spike recordings.

Official archives downloaded and verified publisher MD5:
- shd_train.h5.gz d47c9825dee33347913e8ce0f2be08b0
- shd_test.h5.gz 3062a80ec0c5719404d5b02e166543b1
- decompressed HDF5 SHA256 as pinned in script/raw manifest:
  train 2bddb4bd46732f09982b7d1631b7c29c19853c73d3d240e3eb32bba909bdd6c1,
  test 47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3.
No raw datasets committed. 20 classes (German/English digits);
official train 8156 and test2264, exactly 2 official test speakers
not present in train. Pilot selected stratified sample indices from
official train and those unseen test speakers, independent of
receiver seed. Reserve panel explicitly excludes every pilot sample
index in respective file. Test speakers same unseen pair across
panels, **not** independent speaker populations.

Input 700 channels pooled to 32 contiguous frequency bins,
time bins10ms over 1.2s, fixed log1p(count)/4. Input event mass and
crop counts measured. Each resampled bin executes one actual native
DualHippocampus EC tick and native Laplace recurrence bit-verified.
This time compression does not preserve original native ms clock
or individual spike times, no exact event-native hardware claim.
Detached V17 antisymmetric, count bag and fixed 8-zone time
histogram all 256 feature slots; same actual input feed, train-only
speaker-fold fit/ridge selection, separate unseen-speaker test.
Equal feature output shapes, not equal total runtime, state,
hardware energy, or entire native owner footprint.

| subset | train/test | native Laplace | antisymmetric | bag | 8-zone time hist |
|---|---:|---:|---:|---:|---:|
| initial, seed997 |120/60|22/60|26/60|20/60|35/60|
| disjoint expanded reserve, seed1009 |160/80|36/80|41/80|27/80|40/80|

Pilot 21,600 actual native local ticks, 1,377,919 public input
events, 12,819 nonempty bins. Reserve 28,800 actual native ticks,
1,903,150 events, 16,934 nonempty bins. Zero cropped events both.
Total **50,400 native ticks, 3,281,069 input spike events,
140 unseen-speaker test samples**. Disjoint train/test indices
between panels verified (0/0 overlap). Anti vs native paired
wins/losses 10/6 then12/7; combined exact count67/140 vs58/140.
Histogram 75/140 vs anti67/140 overall; second panel anti41 vs40,
not robust dominance. Training-fold scores and full per-sample
predictions included. Do not equate this with standard full
20-class benchmark accuracy or a native learned classifier:
native trajectories plus detached linear readout only. No
promotion into default memory; next V40 more extensive same official
speaker-disjoint qualification, compare multi-timescale histogram/
native readouts, additional sample diversity, causal temporal
reversal controls, equal budgets and independent untouched reserve.
Three focused CPU tests (event mass, deterministic disjoint split,
prior subset exclusion).

Reproduce using official archives:
    mkdir -p /tmp/lane-shd
    cd /tmp/lane-shd
    curl -fsSL https://zenkelab.org/datasets/shd_train.h5.gz -o shd_train.h5.gz
    curl -fsSL https://zenkelab.org/datasets/shd_test.h5.gz -o shd_test.h5.gz
    gzip -dk shd_train.h5.gz
    gzip -dk shd_test.h5.gz
From research checkout with h5py 3.15.1 and CPU torch:
    export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -m pytest -q tests/test_research_shd_native_memory.py
    python tools/probes/deep_research_v_shd_native_memory.py --assets /tmp/lane-shd --output-dir /tmp/v39
    python tools/probes/deep_research_v_shd_native_memory.py --assets /tmp/lane-shd --seed 1009 --split-seed 20261230 --exclude-raw /tmp/v39/raw.json --train-per-class 8 --test-per-class 4 --output-dir /tmp/v39reserve
