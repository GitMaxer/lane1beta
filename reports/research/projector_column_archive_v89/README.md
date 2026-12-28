# V.89: exact native output projector column-dictionary archive

Weight-sharing context: [Deep Compression, Han et al.](https://arxiv.org/abs/1510.00149), ICLR 2016. Unlike learned quantization, this mechanism detects **bit-identical existing columns** only, never rounds/merges distinct weights. Prior Lane compact-support solve already mathematically shares absent columns; this implements a general bounded persistent archive of the actual final native weight matrix, including arbitrary identical columns and vocabulary order. Exact raw bytes including signed zero checked. Deterministic canonical JSON + fixed-width float dictionary, external byte and logical native-weight digests, coordinates and dtype bound at load. No pickle. Reconstruct full ordered native W; every output candidate remains present and competing. No runtime sparse compute or training archive claim.

Actual public material BPE seed1451 (known mechanism independently reacquired), 12 native teacher acquisitions,168 physical teacher ticks. Compare untrained native projector, old-only native ridge, cumulative union, revised clean native ridge after removal. 518×287 FP32, 592,368 B full weight:

| Native matrix | Unique actual byte columns | Full archive bytes incl metadata | Dense / archive | Exact logical hash |
|---|---:|---:|---:|---:|
| Untrained |287|594,736|0.996× (larger)|yes|
| Old fit |4|10,158|58.31×|yes|
| Union |6|14,286|41.46×|yes|
| Revised |6|14,286|41.46×|yes|

Sparse target support creates naturally equal absent columns in this native centered ridge. No compression guaranteed for arbitrary fully supported/projected weights, as untrained control proves. Exact archived W independent of sufficient-statistics archive V80/V82; encoding does not support future retraction/training without original statistics. Reconstructed revised W vs original dense: 16 actual native independent free rollouts,200 whole physical clocks,8/8 paired full raw rows exact; each1/8 complete,3/8 first. No language improvement or inference acceleration claim; full W allocated for native decode. Separate detached compute audit next. No native default change.

Reproduce: python tools/probes/deep_research_v_projector_column_archive.py --assets /tmp/lane-public-gpt2 --output-dir reports/research/projector_column_archive_v89. Unit tests test_research_projector_column_archive.py 2 passed.
