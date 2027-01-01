# Reproduce P91 strict gate and archived diagnostic

Pinned common `f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8`, exact P60/P77 experiment directories, CPU torch2.6.0+cpu/NumPy, official GPT2 BPE under native asset root. Separate original aborted P91 stream and P60 raw; neither duplicated in package. Uncompressed exact SHA in failure.json. No historical full-state reproducibility claimed.

```bash
repo=/path/to/lane1beta
E="$repo/experiments/knowledge_core_unification"
P="$E/purple_source_fact_preparation_v91" # adjust to containing directory
D="$E/purple_current_continuation_v60"
V="$E/purple_unsupported_epistemic_localization_v77"
asset_root=/path/to/native-assets-root
export TMPDIR=/path/to/large/disposable/scratch
export PYTHONPATH="$P:$D:$E/relation_native:$E/native_pilot:$E/pole_reader:$E/pole_writer:$E/pole_witness:$E/context_transport:$E/fact_trace_bank:$E/relation_edge_index:$E/relation_panel:$E/relation_fact_proposal:$E/next_native:$repo:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python "$P/audit_failure.py" /path/to/exact-p60-a144.jsonl.gz /path/to/exact-p91-aborted.jsonl.gz "$P/run.log" --out "$TMPDIR/p91-failure.json"
cmp "$P/failure.json" "$TMPDIR/p91-failure.json"
python "$P/task_rival.py" /path/to/exact-p60-a144.jsonl.gz "$V/results.json" --out "$TMPDIR/p91-rival.json"
cmp "$P/task_rival.json" "$TMPDIR/p91-rival.json"
(cd "$P" && python -m unittest -v test_scope)
# Optional costly independent qualification replay; never bypass strict historical full-state gate.
python "$P/run.py" --assets "$asset_root" --repo "$repo" --donor "$D" --raw "$TMPDIR/p91-repeat.jsonl.gz" --out "$TMPDIR/p91-repeat-result.json" --seconds 1450
```

Frozen actual run aborted at `AssertionError: P60 owner exact mismatch`. Reproducing frozen failure **audit** is deterministic; a fresh actual run may differ in unobserved components and cannot be called matched unless original full-state gate passes. No proposed native cue arm was executed. 
