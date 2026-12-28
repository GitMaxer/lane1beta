# V30 — equal-state recurrent LIF memory topology and silence-control falsification

Started ~01:29 UTC. Primary source: [Liu et al., LIF Recurrent Memory,
ICML 2026](https://proceedings.mlr.press/v306/liu26do.html), full paper
equations (2), (7)–(10) inspected from official PDF. Their trained
four-neuron input/memory/context/output LRMM, learned global
modulatory matrices and recurrent learning are distinct from this
fixed scalar signed-input comparator. No claim to reproduce their
benchmark, efficiency or learned model.

For each actual native EC coordinate, four FP32 membrane voltages
and four FP32 spike indicators (1024 dynamic bytes at D32, equal
native 8-channel Laplace state). Causal soft reset
`u[t]=alpha*(u[t-1]-threshold*s[t-1])+I[t]`.
Memory receives previous context spike, context uses fresh input and
memory spikes, output uses fresh context; fixed zero-centered
clipped currents from the actual presented EC coordinate and previous
output spike. Compare cut memory feedback, weak .12, strong .30;
all have equal dynamic storage. This is a detached observer of the
actual native DualHippocampus EC trajectory, not its physiology.
Native alpha tensor 32 bytes vs four-shadow alpha 16 bytes (fixed
scalar parameters separately). Train-only group-fold linear
classification/recall, exact switched-order same BPE-independent
EC bag, native full rollback. No external input order label during
state evolution.

## Panel A
3 fresh seeds 769/773/787: 10,482 actual native hippo ticks, 120
trajectories, 210 same-bag paired delay observations, 180 train/240
heldout rows; delay128 60 rows per arm. Table sums:

| arm | order correct /60 | both orders /30 | mean recall MSE |
|---|---:|---:|---:|
| native |31|1|.02378|
| antisymmetric V17 |50|21|.02251|
| bag |30|0|.02330|
| cut LIF |32|2|.02354|
| weak LIF |30|1|.02360|
| strong LIF |45|16|.04572|

Strong LIF seems useful for raw classification but poor recall and
**285,664 internal spikes during silent native input** (aggregate
344,647 total), max membrane 11.67 and 53 spikes on final silent
coordinate step. It fails a physiological activity/stability
qualification. Weak 17,288 silent spikes vs cut 1261; do not use
persistent self-excitation as a free storage mechanism.

## Panel B — local measured present-event gate
Fresh seeds 797/809/811, same actual native inventory 10,482 ticks,
240 heldout rows, gate on current EC coordinate nonzero (no label,
delay, or future knowledge). Gate cuts previous context feedback AND
output-driven modulation when coordinate silent. Does not suppress
native spikes or change native clock. Compare to exact same ungated
parameters with simultaneous actual trajectories.

| arm | order /60 | both /30 | recall MSE | silent-input internal spikes |
|---|---:|---:|---:|---:|
| native |30|0|.02446|N/A|
| anti |45|15|.02315|N/A|
| cut |30|2|.02357|1096|
| weak |28|1|.02372|15603|
| strong |43|15|.04290|305570|
| weak gated |31|3|.02365|1042|
| strong gated |33|4|.02356|12439|

At equal storage the input gate cuts strong silent spikes 95.93%,
max membrane from 11.81 to 2.24, max final silent spikes 59→0,
but loses the order benefit. Antisymmetric trace remains preferable
on this task. No promote: no evidence the fixed four-role topology
supersedes native/anti or that any candidate improves G3. Paper uses
learned recurrent currents, not our fixed parameters. Count actual
shadow internal spikes, **not** energy units or GPU throughput.
Total 20,964 actual native hippo ticks, 480 heldout rows over 6
fresh native owners; six focused CPU tests (V17 plus new).

```sh
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_research_lif_memory.py tests/test_research_temporal_order_bank.py
python tools/probes/deep_research_v_lif_memory.py --output-dir /tmp/v30
python tools/probes/deep_research_v_lif_memory.py --seeds 797 809 811 --gated --output-dir /tmp/v30gated
```
Raw second panel [here](../lif_memory_v30_gated/summary.json).
