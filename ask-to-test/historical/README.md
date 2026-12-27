# Historical research, 27 December 2026

The initial experiments used `GitMaxer/lane1beta` pinned at `22816b81c119e959197e725738e33077202fbba5` (the receipts use matching full/short source identifiers), a disposable Flat, CPU PyTorch 2.14.1 and Google Colab Free Tesla T4 where indicated. Many probes reuse the repository's `tiny_core` fixture and synthetic category inputs/vocabulary; they do not establish native language competence. No master checkpoint, private corpus, or production mutation. The causal interventions were temporary, restored and not proposed as default changes.

The 22 final reports are grouped below, with 33 standalone probe/support scripts in [`probes/`](probes). JSON embeds original source and raw records in many cases. Large receipts are gzip-compressed (`gzip -dc receipt.json.gz`); smaller ones are readable JSON. [manifest.json](manifest.json) records SHA-256 of every delivered receipt/script and original JSON bytes before reserialization/generalization of temporary paths. Intermediate duplicative Colab orchestration, credential files, authorizations, and private paths are excluded. Scripts target the pinned historical SHA; run from that checkout with dependencies installed, e.g. `PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python /path/to/ask-to-test/historical/probes/<probe>.py ...`. Read each script's argument parsing and receipt before running; use platform resource guards. Device arm, geometry, synthetic seed and controls are recorded in the corresponding receipts. Exact reproduction of old CUDA requires a matching CUDA/PyTorch environment; never infer GPU results from CPU-only tie-choice surrogate.

- [Hardware](hardware/README.md)
- [Learning](learning/README.md)
- [Context](context/README.md)
- [Physiology](physiology/README.md)
