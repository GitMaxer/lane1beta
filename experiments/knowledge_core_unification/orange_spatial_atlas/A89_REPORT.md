# A89 | Learned sparse spectral support and physical modality isolation

A88 learned a meaningful harmonic C64 metric from pairwise similarity of
separate future measured sensor windows. A89 compares explicit supports
on the same 19 early-observed input coordinates: dense, 19 pure anchors +
13 dense, modality-local (accelerometer/gyro), balanced mixed/local,
7 anchors + local/mixed, randomly grouped controls of same budget, and
time-blocked groups. Same 32 phase pairs, nonnegative weights with floor,
unit norm, bounded pure-plane phase, FIT objective/CAL checkpoint.
No native reader or target label at use. Three fresh participant-disjoint
HAPT splits, 165 actual sources; same observed dataset across seeds.

A CAL-only policy selection requires at least 18 real coordinates remain
exactly unaffected during either accelerometer or gyro factor replacement.
This tests geometric support, not physical causal independence.

| support | mean HELD RMSE | preserved real coordinates acc/gyro | FP32 numeric model B (incl normalization) |
|---|---:|---:|---:|
| dense | .17317 | 0/0 | 2712 |
| anchors + dense | .18011 | 20/20 | 1344 |
| local19 | .19465 | 32/32 | 864 |
| balanced19 | .18788 | 28/28 | 1024 |
| balanced7 | .17578 | 24/24 | 1568 |
| random19 | .17514 | 20/20 | 1024 |
| temporal19 | .18796 | 20/20 | 888 |

CAL selected balanced19/anchor_dense/balanced7 across seeds, mean
.17722 versus dense .17317 (+2.34% error), preserving 20–28 real
coordinates per modality mutation and reducing numeric model payload
42–62%. Physical grouping does not uniquely beat random support;
no universal best factor layout. All actual learned sparse frequencies,
weights and FIT normalization are saved, not merely hyperparameters.
FP32 spectral dot error ≤2.76e-7 across all held pairs (same normalized
coordinate input); A90 separately rederives FP32 normalization and
cold portable C from raw source coordinates.

No claim of independently acquired semantic facts, whole-organism
integration, actual causal modality separation, or equal total memory.
Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_sparse_spectrum_atlas --hapt /path/to/uci341.zip.
Source https://doi.org/10.24432/C54G7M (pinned archive).
