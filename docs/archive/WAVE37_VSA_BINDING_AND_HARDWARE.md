# Wave37: exact canonical VSA dispatch and modular-orbit safety

Base `a18c5f03423eeaf1bc414ccc47d6cdca9fa34d0a`. No GPU/G3, runtime clock, learned weights, BPE tree, native token-address mapping or training rule changed for conforming/default geometries.

## Exact CPU dispatch optimization

`CompositionalVSABPEEncoder._vsa_bind_bins` takes a list of base leaf 8×5 uint8 arrays. For each of L leaves, original code launches small int64 tensor roll/add/mod and sum operations; these are spatially tiny (5 entries per structural module). For canonical CPU 8 modules ×5 active uint8 contiguous bins, 256 bins/module and 2≤L≤512, read each leaf once and evaluate original ordered integer recurrence in Python. `torch.roll(x,p)[j] = x[(j-p) mod 5]`; the modular recurrence is unchanged for every j. Even max historical per-step sum < 16,000 (L≤512), far within int64. Hash per leaf sum≤40×255=10,200; original 31-bit mask preserved each step. No reordering of module3/4 collision-resolution, module5–7 hash winner top-k, SDR scatter or FP32 projection summation. No cached data, no mutation or changed returned dtype. Long, noncanonical, strided, GPU and other dtypes stay on reference tensor recurrence. L=1 original early return unchanged. Python loop code is appropriate only for this tiny CPU representation; no claim it is the fastest GPU algorithm.

## Actual geometry defects

1. Uniqueness resolution advances candidate by 37 modulo `bins_per_module`. The finite orbit length is `m/gcd(m,37)`; for custom m=37 each iteration returns the same candidate, so a duplicate causes nontermination. Constructed a real encoder and two distinct five-bin leaf rows producing five equal accumulated addresses, then invoked native `encode_token_id` via actual BPE merge. New orbit completion check raises `ValueError` rather than hang or silently remap. A valid custom 37-bin composition that did not collide still returns exactly historical result. Apply the same guard to OOV module6; directed downstream OOV probe test. No new collision mapping is proposed.
2. Historical base encoder saved top-k index as uint8 without checking width. Reproduced by loading historical base source: 512 base tokens, eight modules×257 bins; **80** raw indices equal to 256, all80 stored as zero. Upfront geometry validation rejects >256 bins/module, invalid dimensions beyond eight hash-prime modules, non-divisible/zero widths and active-per-module beyond hashed winner window. Default 8×256×5 untouched; small base-only 4-module fixtures remain valid. Existing checkpoint-loaded geometry is not rewritten or migrated. Custom wider address types or non-power-of-two hash design need explicit compatibility study, not silent coercion.

## Tests

25/25 new directed CPU tests. Related suite 69/69 checks passed before final OOV test, then directed tests 25/25 with final OOV test (70 unique passing). One unrelated `InformationTests.test_data_document_and_window_disjoint` in initial run failed solely because `results/corpus_05.json` is absent, confirmed absent from exact base git tree; explicitly deselected rather than claim success. Test reference copied verbatim from original `_vsa_bind_bins`, compare exact bin bytes L=1,2,3,5,8,16,32,64,512,513 with canonical uint8 and int64 fallback. Actual `_token_bins`, `encode_token_id`, `project_token_to_cortex`, `compile_cortical_table` use real BPE merge fixture across base/composed/unresolved IDs; FP32 cortical projection raw bytes and complete encoder exported state SHA unchanged, input tensor versions unchanged. Directed collision/geometry checks and OOV probe. No actual G3 or full organism execution.

Commands (Torch 2.16.0+cpu, 2 threads):

```
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_wave37_perf_vsa.py tests/test_v24_sensory_i16_regressions.py tests/test_v22_learning_sdr_dendrite.py tests/test_information_probe.py -k 'not test_data_document_and_window_disjoint'
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_wave37_perf_vsa.py
```

## Timings

8 alternating repetitions, historical literal source vs actual new method; 5–200 calls/rep based on leaf count except projection 12×24 composed-token calls per rep. Shared cloud contention; CPU process and wall time in ms/call, median. These are isolated binder / actual sensory projection entry-point timings, not full organism. Random uint8 synthetic leaves and real tiny BPE merge vocabulary, not actual G3.

| Leaf length or entrypoint | Wall old→new | Process CPU old→new | CPU ratio |
|---|---:|---:|---:|
|1 unchanged route|.00183→.00210|.00183→.00310|no win, tiny dispatch noise|
|2|.29065→.27495|.29070→.27500|1.06×|
|3|1.01541→.73377|.98493→.73377|1.34×|
|4|.56594→.40217|.56382→.40185|1.40×|
|8|.60063→.46335|.60025→.46336|1.30×|
|16|1.70627→1.06773|1.69916→1.04393|1.63×|
|32|3.39120→1.23760|3.39123→1.23776|2.74×|
|64|5.34466→1.68171|5.34432→1.68199|3.18×|
|512|22.49302→5.40772|22.49491→5.40954|4.16×|
|513 unchanged route|33.60059→33.23486|33.68202→33.23564|noise control|
|actual `project_token_to_cortex` composed IDs|.57125→.49295|.57124→.49040|1.16×|

Long-leaf upper endpoint is a stress case, not typical token. Actual frequency and complete runtime cost must be profiled on exact organism. L1/513 not optimized. No GPU or full native tick speedup claim.

## Hardware / representation research

- [Frady et al., Variable Binding for Sparse Distributed Representations](https://arxiv.org/abs/2009.06734) derives sparsity-preserving local block binding and compares lossy general sparse binding. [Renner et al., Sparse Vector Binding on Spiking Neuromorphic Hardware Using Synaptic Delays](https://www.sandamirskaya.eu/resources/ICONS_2022_Renner_VSA_Loihi_binding.pdf) demonstrates modulo-index block binding implementation on neuromorphic hardware. Their one-hot block algebra is not identical to Lane1 multi-item 5-per-block ordinal binding and collision resolution. Use the mathematical structure for compact integer computation, not a claim of injectivity or drop-in replacement. Native role-separability audits remain necessary. The current exact optimization changes no collision classes or learning capacity.
- [PyTorch topk](https://docs.pytorch.org/docs/stable/generated/torch.topk.html) warns tied index selection is not guaranteed stable; compiled/batched topk can alter addresses despite same scores. Native module5–7 winner order and exact FP32 projection reduction kept unchanged. For potential many-token external table compilation, compare ordered IDs and raw projected bytes separately, including tied-score/multiple equal binary winners, OOV tags, duplicate bins and rollback. Never force address remapping for speed.
- [NVIDIA CUDA kernel fusion, 2026](https://developer.nvidia.com/blog/?p=119743) discusses eliminating intermediate memory traffic and launch overhead. Bind input size is 40 bytes per leaf; for L=16 just 640 B, so dispatch and host sync may dominate arithmetic. Current GPU tensor route has one hash `.sum().item()` per leaf plus two accumulated module-list reads, *not* demonstrated GPU speed. Hypothesis: one bounded int64 packed leaf matrix, `sum` by leaf and deterministic host transfer (≤L×8 bytes + 2×5 bins), one fused gather/reduce integer kernel, then ordered collision resolution and same hashed winner. A native GPU branch requires actual T4 parity with canonical CPU route and unchanged CUDA owner state, no fusing FP32 projection order, raw receipts/time on same G3 and isolated launch profiling. [NVIDIA Nsight Systems latency guide](https://developer.nvidia.com/blog/understanding-the-visualization-of-overhead-and-latency-in-nsight-systems/) explains measuring enqueue/dispatch/synchronization separately; kernel latency itself isn't all wasted work. No new CUDA execution in this wave.
