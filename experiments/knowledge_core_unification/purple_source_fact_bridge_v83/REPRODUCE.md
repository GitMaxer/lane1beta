# Reproduce P83
Run with exact current common native components and sibling sealed P58, P64, P60 code. Set directories explicitly. Python3, CPU PyTorch, NumPy, official GPT2 BPE assets and normal repo runtime dependencies. No full Flat owner, no training or GPU.
```bash
repo=/path/to/lane1beta
E="$repo/experiments/knowledge_core_unification"
export P58_DIR="$E/purple_hdvsa_occurrence_registration_v58"
export P64_DIR="$E/purple_hdvsa_pending_usage_v64"
export P60_DIR=/path/to/P60-directory-containing-gate.py-component.py
export PYTHONPATH="$PWD:$E/relation_native:$E/native_pilot:$E/pole_reader:$E/pole_writer:$E/pole_witness:$E/context_transport:$E/fact_trace_bank:$E/relation_edge_index:$E/relation_panel:$E/relation_fact_proposal:$E/next_native:$repo:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python run.py --assets /path/to/data/gpt2 --repo "$repo" --out /tmp/p83-replay.json
cmp /tmp/p83-replay.json results.json
sha256sum -c SHA256SUMS
```
Runner verifies exact P58/P64/P60 helper hashes and P60 native current common source pins, exact actual BPE receipt sites and owner scopes, component assertions and exact source snapshots. A positive joint read-only witness is not any authorization to acquire/write/recover/execute; all flags false. No stand-in fake acquisition objects; negative copied objects deliberately fail.
