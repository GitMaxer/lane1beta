# Round 11 — exact CPU dense block connector assembly without full coordinate pairs

Exact R10 base `faa4ace382e2586f7304dc8d6f8a7d608ce16875`; CPU PyTorch 2.6.0+cpu. Existing configured dense fallback materializes two int64 tensors of full logical stored-block weight size, then `index_put_(accumulate=True)`. Even if each physical row's block addresses are unique, it pays for flattened coordinates. The sparse einsum path, STDP, biological law, routing and crossover selection remain unchanged.

For *large* ordinary CPU FP32/FP64 dense fallback, non-grad inputs/weights, valid native shapes, finite values, and unique per-row addresses, view the same zero-initialized dense matrix `[R,S,C,S]`; use `scatter_add_` along pre-block dimension with expanded view of col_indices and `weights.permute(0,3,1,2)`. This is the same old arithmetic `+0 + w` exactly once per unique coordinate, including signed zero; same output GEMM and telemetry. No cache or persisted object, no assumption of weight immutability. CUDA, reduced precision, gradients, duplicate or invalid/negative coordinates, small paths, and nonfinite weights keep exact old method. Candidate requires `min(n_pre,n_post)>=512` and stored blocks >=196,608 elements, because smaller benchmark declined. Uniqueness/range/finite checks cost included. No claim of peak allocator savings; old two flattened int64 coordinate arrays logically cost 3,145,728 B (512×512,K12) or 12,582,912 B (1024×1024,K24), candidate avoids those full coordinate allocations.

## Actual owner timing

`tools/probes/nightlab_round11_connector.py --quick --threads 1 --output <json>`: actual `BlockSparse32x32Connector.forward`, baseline class method independently reproduced, all pre-timing raw output/state SHA exact; profiler confirms scatter path and absence of old index_put. Six alternating 3-call repetitions after warmups, single CPU thread. Paired process CPU medians (wall medians nearly identical):

| Geometry | Batch | old ms | candidate ms | speedup |
|---|---:|---:|---:|---:|
|512,K12|1|2.036|1.405|1.45×|
|512,K12|8|2.256|1.428|1.58×|
|1024,K24|1|10.371|6.635|1.56×|
|1024,K24|8|11.324|7.397|1.53×|

Raw final paired timing [evidence](round-11-connector-evidence.json). Earlier shared CPU contention measurements were noisy; pre-guard exploratory actual owner process medians showed 256,K6 slower (0.54× each B1/B8), and 512/1024 improved ~1.75–2.14×. Keep size guard rather than extrapolating. [Exploratory evidence](round-11-connector-exploratory.json). Independent math prototype with actual two dense assembly operators tested randomly duplicated mappings under 1/2 CPU threads; float32/64 observed exact, **FP16 and BF16 differed**, max abs .0078125 and .03125 respectively. Do not infer bitwise half precision equivalence or rely on duplicate ordering; preserve fallback. [Experiment log](round-11-connector-matrix-experiment.txt) and script `tools/probes/nightlab_round11_connector_matrix_experiment.py`.

## Parity and scope

Actual connector tests include 1/3 batches and FP32/64, BF16/FP16 fallback, nonfinite, duplicated addresses, explicitly negative legacy index, gradient path, size guard, in-place unversioned `.data` weight mutation, topology reorder and actual local STDP; full raw owner SHA and output bytes match old independent path. Actual 2×512 MoE native 3-tick route history paired at exact same restored owner, dense K12 configured solely for fixture, both real connectors used, output/state SHA match each tick and exact anchor restore. Additional profiler test directs only admitted layouts to scatter; autocast + deterministic CPU context exact. **Not a G3 default-path speed result**: the ordinary width1024/K3 connector uses the sparse branch and is not changed. No GPU, full-organism timing, checkpoint, main, or trainer modifications. E/I/C/R=5/2/1/1 score11 verified CPU candidate on explicitly measured dense scope.

Dedicated gate: 27/27 CPU tests in 7.98s, one pre-existing pytest warning. Twenty-six parity/control cases characterize both candidate and fallback; the large ordinary profiler dispatch case specifically checks adoption, not a bug in the former path. Run `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_nightlab_11_connector_dense.py`.
