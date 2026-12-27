# Exact immutable leaf runtime codec optimization

Base `5abf6fb8920b6b1e00dad415f259095fef426ba6`. Default runtime codec only:
exact immutable **Python** `None`, `bool`, `int`, `float`, `str` and `bytes`
were already returned unchanged by export/restore and cannot contribute any
tensor storage, object/RNG receipt, or structural marker. Avoid unnecessary
recursive calls for those exact types while preserving container ordering,
custom current mapping/list lookup and object getter/setter order, subclass
fallback, and public tree format. Root overlap and generator-ledger preflights,
nonleaf validation, every tensor/raw-byte comparison, version checks, disk
before-images and restore behavior remain intact. No cross-snapshot cache,
geometry or physical state change; strict runtime source identity nevertheless
changes and must be re-pinned for private G3 qualification.

## Bounded CPU measurement

Actual native 3x128 `evaluation_context → pure_neural_generate_response` (two
max tokens, seed 17/29/53, one thread) on the same restored owner, 8 randomized
paired A/B evaluations per seed. The probe loads only the six literal affected
function definitions from the exact pinned baseline file SHA
`a9cd763f37ffac5358b02b9500a2e0274910d9a7a5b98aa84eabd3a0dbad17b8` and
restores every imported call-site alias immediately after each reference arm.
24/24 exact raw free-response/anchor hash pairs (wall latency excluded from
result hash). Independent untimed **unprojected** in-evaluation response and
full runtime SHA match for all three seeds, same-owner restoration exact.
Post-evaluation hashing is outside the timing interval.

| Median read-only evaluation phase | Baseline ms | Candidate ms | Median paired ratio |
|---|---:|---:|---:|
| Enter | 4.064 | 3.392 | 1.213× |
| Native decode | 119.726 | 110.259 | 1.093× |
| Exit/restore | 15.525 | 13.765 | 1.127× |
| Total | 138.862 | 128.296 | 1.089× |

Candidate total faster in 21/24 matched pairs; median paired total ratios by
seed 1.079× / 1.081× / 1.114×. Initial alternating separate-process benchmark
(18 rows each arm) was mixed, including a slower seed17 candidate; no broad
wall-time claim based on that noisier comparison. Separate 3-eval cProfile
sample: 47,004→9,033 restore and 48,426→10,935 export recursive calls; all 48
overlap preflights, 4,677 tensor byte comparisons and 9 validation entrypoints
retained in both. The result is a CPU fixture-specific optimization, not
accelerated physics, improved learning or verified T4/G3 speed.

## Reproduction and tests

```sh
git show 5abf6fb8920b6b1e00dad415f259095fef426ba6:ziwago/cortex/moe_cortex.py > /tmp/leaf-reference.py
PYTHONPATH=.:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python tools/probes/runtime_immutable_leaf_codec_parity.py /tmp/leaf-reference.py --pairs 8
```

Local gate **85/85 CPU passed**, including 6 dedicated exact-value/container
and getter, alias/overlap, versioned/volatile storage, RNG, malformed reference,
selective path tests and existing checkpoint-memory, tick admission, runtime
paths, generation, snapshot budget, rollback and strict-content suites. No
GPU, full-scale memory, private checkpoint or natural-language claim.

## Corrected guard and admission decision

The non-callback identity guard `dc56f49` replaces class hash/equality with
identity integers. A custom metaclass that raises on both operations now
passes adversarial exact-value handling; 86 focused tests passed. The
corrected guard was separately checked on seed17: 8/8 paired actual native
outputs and post-restore anchors matched; one untimed complete in-evaluation
state matched. Median paired total ratio 1.046×, but pooled total medians
157.953→165.096 ms; enter 4.095→3.444 ms, exit 16.045→14.148 ms and decode
138.680→140.556 ms. The earlier 24-pair benchmark does **not** establish
corrected-guard performance. This candidate stays on a research branch
until repeating a multi-seed measured speed gate and combined compatibility.
