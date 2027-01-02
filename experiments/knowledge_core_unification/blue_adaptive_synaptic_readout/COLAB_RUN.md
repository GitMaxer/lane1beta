# Colab-compatible linear moment kernel check

This is a portable validation entry point, **not an executed Colab run**. Current remote Colab browser was signed out and no connector/runtime available. No allocation or quota retry was attempted.

In an already authorized free Colab runtime (GPU only if actually assigned), check `torch.cuda.is_available()` and `torch.cuda.get_device_name(0)`. Do not loop allocations. Use the exact Blue commit containing this directory, sparse checkout the pinned research paths, no private data/model upload. Run the existing public own fixture archive from `experiments/knowledge_core_unification/blue_single_physical_window`:

```sh
P=experiments/knowledge_core_unification/blue_adaptive_synaptic_readout
OLD=experiments/knowledge_core_unification/blue_single_physical_window
PYTHONPATH="$PWD:$PWD/$P/temporal_relational:$PWD/$P/component" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python "$P/component/moment_kernel_benchmark.py" --receipts "$OLD/receipts" --release "$OLD" --device cuda --output /tmp/blue_moments_cuda.json
```

If CUDA is absent, use `--device cpu` or `--device auto` and report actual device. The script refuses if explicitly requesting unavailable CUDA. Compares current device arithmetic on 24 historical tapes with canonical FP64 and records numerical errors, timing and requested device. This is a linear grounded numeric kernel test, never a native GPU organism qualification or an energy measure. Pay nothing and release the runtime when complete.
