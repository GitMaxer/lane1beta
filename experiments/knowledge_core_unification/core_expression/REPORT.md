# Core expression bottleneck: actual A2939 post-A read vectors

Retrospective diagnostic, not new organism training or a production decoder. Six exact raw files pinned by SHA256; actual eventful onset read (516 FP32 coordinates), presented input and query (64 FP32 each) extracted with typed digest verification and exact full-vocab score bytes. All 16 post-A rows per arm; opposite retained as rejected control, not a valid contender. Independent repeated output byte-identical. Fixed four known names only, 8 post-A train rows (2 per name), 8 held rows. Ridge dual fit with fixed 0.1 regularizer and total train scatter normalization, Euclidean centroid as second estimator; no fit or hyperparameter selection on held labels. Actual full-vocab argmax restricted to four classes does not change any outcome. Capture is post-acquisition evaluation, not training-time features; held labels used only in retrospective diagnostic.

| Arm | Native full-vocab onset train/held | Fixed ridge actual read train/held | Centroid read held | Cross-target exact read aliases (pairs, all 16) | Train read centered rank |
|---|---|---|---:|---:|---:|
| stock | 2/8, 2/8 | 2/8, 2/8 | 2/8 | 36 | 1 |
| fallback | 2/8, 2/8 | 2/8, 2/8 | 2/8 | 60 | 1 |
| witness | 3/8, 1/8 | 4/8, 2/8 | 3/8 | 12 | 3 |
| witness_geometry | 5/8, 3/8 | 8/8, 5/8 | 5/8 | 0 | 7 |
| witness_geometry_sham | 4/8, 3/8 | 8/8, 5/8 | 6/8 | 0 | 7 |
| opposite (FAIL) | 5/8, 2/8 | 8/8, 1/8 | 1/8 | 4 | 7 |

Evidence: exact read alias collisions and loss of rank block even supervised four-class separability in stock. Source-qualified memory plus either angular transform yields full observed train centered rank and zero exact cross-target read collisions. Existing decoder does not use all separable signal: small fixed probes classify five held names instead of native three, but probes are restricted to four labels, do not produce EOS, and cannot be interpreted as native learned generation. True role direction still fails to beat sham on held read ridge or centroid. The 64D presented-input and actual query controls show different behavior: true 6/8 and 3/8 held ridge respectively, sham 5/8 and 5/8. No generalization claim from one seed. Next native experiment must encode role/context invariance, preserve independent source authority, improve actual readout learning on original full BPE vocabulary and include held matched sham plus unseen seeds. Don't directly install these fitted weights or make a four-token decoder.

Reproduce: `python actual_readout_probe.py /path/to/original/rawdir --out report.json`. Raw hashes pinned in source. NumPy FP64 analysis; no torch or owner reconstruction required. Result SHA256 `9256a01ced5ca96561c1a222b02235abe81894fd9fd1baf64a22c0a13cb9af13`.
