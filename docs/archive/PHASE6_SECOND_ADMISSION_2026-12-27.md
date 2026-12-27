# Second selective admission — Phase 6 and compact volume

Base `cad6c5d7aba3f75a7682516649ec79fb3de0924f`; source candidate
`1e19386db3e8a20545cdc3eab2e1502ad8d13954`. This is a selective port, not
an experimental branch merge. Runtime source SHA256 (public checkout)
`49095a219548737326a25e0dd19ed35fce7706ab711f457ec985edd3abbff1c1`.
The `training/` Git tree remains `7ae0bdab2877bd1266a15aef10f58aeb85085e34`.
No private G3 state, corpus, new GPU job, weight installation or scientific
language promotion. The source pin has changed again; a future candidate
must be qualified on its own complete source and actual trainer fit path.

## Genesis: exact arithmetic and less CUDA host traffic

Source [PR #19 d294eca](https://github.com/GitMaxer/lane1beta/commit/d294eca2f60f34e892a738390b01f4b366595cc5).
The original candidate narrowed integer counts into a common floating
receipt and computed several means in FP64. The port keeps every existing
reduction in its own dtype and groups only completed, same-dtype/device
scalar values. It retains independent `.item()` reads for CPU, mixed
geometry/device/dtype and non-plain tensors. In the valid homogeneous
CUDA path, homeostatic row-scaling reads 20 scalar values in five groups
(excluding existing numerical and validity guards), PDSR telemetry four
integer reads in one group, and five diagnostic counts in one group. No
new runtime attribute or learned update rule. Directly executed packed
CPU oracle tests include FP16/32/64, no valid rows, no target, zero rate,
NaN/Inf pathology, disabled learning, sign bits, exact `2**54+1` counts,
partial/closed/silent batches, nonfinite apical hints and telemetry on/off.
Independent exact checkout comparison: **54/54 Genesis scale and 30/30
PDSR signatures** including raw receipts, input/output and owner state.
Complete two-line JSON SHA256 `a76a2803e5d4ec3e54dad5e5bdfa87fbe46884c5134bc81af976ceb71387731b`.

CPU grouping was slower on the 32/128/1024 synthetic square owner microbench
(155.89→178.92, 237.62→240.07, 12615.59→13158.67 µs); therefore **CPU stays
on scalar transfers**. No actual CUDA transfer speedup claimed. CUDA tests
are explicitly skipped on this CPU host, not silently counted as passes.

## Delay ring: transactional detached reference, not live wiring

[Corrected component](../../tools/probes/phase6_delay_ring.py) from the same
PR. Stage all rows and validate exact binary source values before replacing
a wrapped slot. Explicit observation mask distinguishes missing zone from
observed all-zero spikes. Validate strict integer clocks/zones/delay,
chronology and congruence, schema, ownership, zero-valued unobserved payload,
canonical trailing bits and complete snapshot before restoring. Reject
legacy ambiguous v1 snapshots instead of inventing observation history.
Read returns an owned tensor. The contract is single-sample, single-owner,
not concurrent or hardware-fault atomicity.

Dense-history tests: six widths 1/7/8/9/127/1024, skipped ticks, rollover,
unknown vs silence, owned snapshots, all rejection paths before mutation.
Component comparison over 128 ticks at 16×1024, maximum delay63,
4 active zones: 188 observed and 836 missing reads exactly match a dense
reference. Spike payload 4,194,304 → 131,072 bytes (**32×**, excludes
metadata) but CPU median **51.02→89.06 µs/tick** (slower). No speed promotion.
Neither the ring nor any heterogeneous axial delay is connected to active
MoE. Future real-owner admission must establish full owner-clock/shape,
all batch semantics, rollback, event provenance and paired CUDA physiology.

## Compact volume source candidate (explicit CPU only)

Source [ecaa513](https://github.com/GitMaxer/lane1beta/commit/ecaa51341c910b106ddfcab088540c651aca24aa).
Port strictly onto the current transactional chemistry; do not copy old
kinetic logic, change precision policy, change persistent field layout or
add a default configuration field. `source_zones` and `source_zone_width`
are declared together, exact nonempty unique physical zone addresses,
CPU FP32, single sample, contiguous non-grad, width multiple of 32,
maximum 16,384 cells. Inactive sources are zero, **all five persistent
fields advance**, NO sources reexpand to full physical geometry *before*
convolution, and current AMP guard, kernel admission, exceptional kinetics,
FP32-or-wider fatigue clock and precommit checks remain. No default activation:
`IntegratedOrganism._distribute_volume_fields(...,compact_sources=True)`
is an explicit diagnostic entry point; the ordinary tick uses its existing
dense path. Unsupported geometry/device falls back to dense at the owner;
the compact component rejects invalid direct requests.

**288 paired component ticks** (3 seeds × 3 geometries × 32 ticks) compare
all five fields byte-for-byte, including cross-zone NO, tiny positive inputs,
inactive decay and threshold/ejection. 24 matched whole native CPU cases
(3 seeds × 2 organism geometries (3×128 and 6×128) × learning on/off × H2S
coagonist on/off); 4 actual physical ticks per case, **96 ticks per arm**;
actual executed compact source shape observed, entire exported runtime,
RNG, combined raster and spike-count window hashes identical at each tick.
AMP and exceptional H2S kinetics controls included; invalid source metadata,
shape, dtype, gradient, corrupted kernel/field and unrepresentable physical
clock rejected before any field commit.

Matched benchmark, 7 alternating repetitions ×64 ticks per geometry/arm,
includes source gathering, full physical integration, normalization and
actuator field slicing. Result state hashes exactly equal, CPU single thread:

| Geometry | Active zones | Dense median µs | Compact median µs | Ratio dense/compact |
|---|---:|---:|---:|---:|
| 3×128 | 2 | 161.50 | 171.63 | 0.941× |
| 16×1024 | 2 | 452.81 | 393.04 | 1.152× |
| 16×1024 | 4 | 553.38 | 448.92 | 1.233× |
| 16×1024 | 8 | 746.19 | 654.51 | 1.140× |

This is a measured component/actuator path improvement for larger sparse
geometry, not 1.23× full tick/training speed. Small geometry is slower.
CUDA, other dtypes/batches, and full native private G3 owner remain gates.
[Raw benchmark samples](PHASE6_SECOND_ADMISSION_BENCHMARKS.json).

## Independent Ask-to-Test results, not incorporated into runtime

Inspected independent ledger [3b8810a](https://github.com/GitMaxer/lane1beta/blob/3b8810a1eb2a20eb20a47c079d51002cf7a83913/ask-to-test/evaluation/README.md).
Actual public fresh 16×1024, seed71 CPU BPE, five output IDs (four explicitly
named colors and EOS), native physical features and fixed non-W owner.
Independently recalculated exact content followed by learned EOS from its
raw committed IDs: before A 0/10; after A 10/10 (new prompt wrappers 4/4);
B-only A 0/10/B 9/10; cumulative sufficient-statistics A+B A 10/10/B 9/10.
Each teaching family captured 12/12 native eventful positions. Retention has
real nonzero acquired-skill denominator but does not establish semantic
composition, full-vocabulary generalization, native online physiology
adaptation or self-improvement. The code only installs a fitted W on a
fresh disposable owner; the ledger is evidence, not a main merge.

A separate independent T4 Phase6 study (older 1a055539/d294eca pins) reports
stock raster/source/route decisions matched on its measured forward windows,
but not exact all-state parity; opt-in PV interventions increased silence,
SLTT aggregate replay NLL worsened 1.21066→1.47569, and learning guard left
T4 retention without a result. Thus no experimental gain/temperature/burst
bundle activation or batched GEMM promotion. Independent evaluation on
cad6c5d: CPU disabling private synapse compression gives 3.089→2.075 s
warm median (1.49×), RSS 2551→3304 MiB; T4 batched exact byte comparison is
slower (3.184→3.362 s). Consider explicit memory-budgeted native CPU opt-in
and preserve all rollback/alias checks; do not blindly disable compression
or port the slower T4 comparator.

## Combined gate

On exact code/CI commit `1e19386` local compilation and collection succeeded
(**7313 collected**, not all executed). Exact selected CPU gate
**3326 passed, 56 skipped, 32 subtests passed**, separate Night Lab
**1006 passed**, zero failures. Three new test files: **86 passed, 37 CUDA
skips** (overlapping the selected gate). After the full combined gate,
repeated 90/90 original native/event/receipt scenarios, 12/12 native SLL
present-predict-learn scenarios, 54/54 Genesis scale and 30/30 PDSR cases;
complete paired JSON bytes match across checkouts. Original native receipt
SHA256 `4edcb257c2945459476783370963c6d66787a114f375fa086fae1c4e435b4d2e`,
SLL SHA256 `32b0fcd9a90acc6f7b04d38d63d528ed4ddd23c632075e0658284c4b83674255`.
No union-of-tests count claimed. GitHub CI is a separate gate.
