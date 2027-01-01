# A88 | Learn the geometry of independently measured future sensor similarity

A86 found learned first-level forecast beats order-heavy signature.
Here use the identical 19 bounded **early observed** first-level/anchor
coordinates (7 integrated time/sensor axes plus 12 before/terminal means)
to learn a C64 kernel from pairwise similarity between two independently
measured future sensor windows. No receiver token, output label, or
future waveform enters the source point at use. FIT normalization,
participant-disjoint CAL and HELD; target RBF scale from FIT only.
Three fresh seeds, 165 actual HAPT source events, 4,608 FIT pairs and
4,182 HELD cross-participant pairs across splits (not independent
participant samples).

Learn nonnegative phase weights with floor and trainable bounded
frequencies, explicit C = sqrt(w_i)(cos φ_i,sin φ_i), unit norm. Dense
32 mixed planes, and retentive 19 pure nonaliasing axes plus 13 mixed
planes. Identical 64 real-coordinate payload; flat/PSD and output-ridge
kernel are strong smaller-rank or output-specific controls (parameter
budgets differ). CAL checkpoint only.

| Source metric | Mean HELD kernel RMSE |
|---|---:|
| flat RBF | .24038 |
| diagonal PSD | .21208 |
| full PSD | .19204 |
| fixed frequencies, learned weights | .21242 |
| learned dense harmonic C64 | .18304 |
| learned retentive harmonic C64 | .19180 |
| output ridge kernel | .20131 |

Dense harmonic improves over flat 23.9% and full PSD 4.7% (all three
seeds). Retentive costs ~4.8% relative to dense, while a one-coordinate
change leaves 36 unrelated pure real coordinates bitwise unchanged in
direct numerical support test. Unit-norm error ≤2.3e−16 and explicit
C-dot/kernel law agrees to 1e−12. Trainable parameter payload:
dense5120 B, retentive2384 B, full PSD2888 B, diagonal152 B; fixed
learned weights256 B plus deterministic random frequency definition.
These are not equal total system memory.

This is meaningful independent **metric learning from observed physical
relations**, not a semantic language or causal law proof. Same source
dataset and receiver-independent kernel objective; participant splits
overlap across seeds. A89 tests more structured local sparse support
and cold serializable learned chart; no runtime activation.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_predictive_kernel_atlas --hapt /path/to/uci341.zip.
Source https://doi.org/10.24432/C54G7M (pinned archive).
