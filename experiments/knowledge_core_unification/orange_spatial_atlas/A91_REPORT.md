# A91 | Frozen continuous C64 base and 256/512D observed feature extensions

A90 learned a portable C64 source geometry. A91 uses the exact A90
calibration manifest and selected chart for each seed (all three
base chart pins match). Retain C64 bytes unchanged, train 192D then
256D harmonic bands on FIT, with learned positive mixture coefficient
and CAL checkpoint. The prior metric retains at least 10% weight per
extension; no receiver-specific output or target input at use.

Two equal numerical widths: redundant harmonics of the original 19
early observed coordinates versus separate additional views of the
**same observed sensor window** (48 DCT, then 21 area +36 moment
coordinates). The added views are not new external source records.
Frequency parameter budgets differ: extra-view models larger than
redundant ones, so this is not total-memory parity. All bands individually
unit norm, entire C512 norm sqrt(3), no global scaling that would change
prefix. Similarity is explicitly weighted sum of unit-band dots, not
unweighted full-vector Euclidean dot. This distinction is essential for
an exact width transition.

Three A89 participant splits, 165 actual sources each. All 990 numeric
prefixes per mode (two widths ×165×3) bitwise exact; base chart pins
exact. Mean HELD future measured pair kernel RMSE:

| source extension | C64 | C256 | C512 |
|---|---:|---:|---:|
| redundant harmonics clean | .17722 | .16584 | .16235 |
| added observed views clean | .17722 | .17572 | .17457 |
| redundant harmonics noise .35 | .18844 | .18113 | .17609 |
| added observed views noise .35 | .18844 | .18697 | .19127 |
| redundant harmonics noise .7 | .24094 | .23692 | .23104 |
| added observed views noise .7 | .24094 | .23922 | .24625 |

Redundant learned bands improve clean base by ~8.4% at C512 and are
consistently stronger than higher-parameter extra-view candidate. The
added observations do not reliably improve the metric; they worsen
robustness at 512 in this sample. More observed descriptors or dimensions
alone are not proof of acquiring knowledge. Fixed base and explicit
band weights permit safe numerical expansion, but new observation
semantics and source qualification remain independent.
No complete learned extension wire or native promotion claimed here.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_nested_predictive_spectrum --hapt /path/to/uci341.zip.
Source https://doi.org/10.24432/C54G7M (pinned archive).
