# Reproduce P60

Run inside an exact checkout containing the common pin `f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8`; Python3, CPU PyTorch, NumPy, GPT2 tokenizer assets and ordinary Lane runtime dependencies. The fixtures use exact repository modules; no external weights or new runtime default. Read `source_pins.json` and `a144_training_pins.json`. All original common source files remain byte-identical.
```bash
repo=$(git rev-parse --show-toplevel)
asset_root=/path/to/native-assets-root # data/gpt2/vocab.json and merges.txt
base="$repo/experiments/knowledge_core_unification"
export PYTHONPATH="$PWD:$base/relation_native:$base/native_pilot:$base/pole_reader:$base/pole_writer:$base/pole_witness:$base/context_transport:$base/fact_trace_bank:$base/relation_edge_index:$base/relation_panel:$base/relation_fact_proposal:$base/next_native:$repo:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest -v test_path
python component.py --assets "$asset_root/data/gpt2" --repo "$repo" --out /tmp/p60-component.json
cmp /tmp/p60-component.json result.json
# A fresh disposable owner plus external backup cache requires adequate RAM and disk.
# Use an overlay-backed TMPDIR, not a memory-backed /tmp if memory is constrained.
export TMPDIR=/path/to/large/disposable/scratch
python live_run.py --assets "$asset_root" --repo "$repo" --raw "$TMPDIR/p60-smoke.jsonl.gz" --out "$TMPDIR/p60-smoke.json"
python audit_live.py "$TMPDIR/p60-smoke.jsonl.gz" "$TMPDIR/p60-smoke.json" --out "$TMPDIR/p60-smoke-audit.json"
python a144_run.py --assets "$asset_root" --repo "$repo" --raw "$TMPDIR/p60-A144.jsonl.gz" --out "$TMPDIR/p60-A144.json" --seconds 1800
python audit_live.py "$TMPDIR/p60-A144.jsonl.gz" "$TMPDIR/p60-A144.json" --out "$TMPDIR/p60-A144-audit.json"
sha256sum -c SHA256SUMS
```
`component.py` exact AST parity for original source-pinned Flat method and RelationQuery scope after removing only added guard/hook. It checks actual native readout/source/lease/fact/edge/trace status, immutable readback and replay, while mocked physical delivery uses actual native window mechanics and real Torch masks. `live_run.py` and `a144_run.py` use the actual free-generation entrypoint and independently observed full native output receipts. `audit_live.py` streams the gzip raw archive, verifies its complete decompressed SHA and terminal restore, validates actual clock/window/score/commit joins and paired refusions. No evaluator label enters admission.

Optional same-known-seed P52 comparison, if prior exact P52 repeat raw wave ledger is available:
```bash
python compare_prior.py "$TMPDIR/p60-A144.jsonl.gz" /path/to/P52/repeat.waves.jsonl --out "$TMPDIR/p60-first3.json"
```
This extracts the same P19 variant-audit signature (actual writer W/matrix lineage, token-result score/hash/clock/winner, native trace receipts) and compares only waves 1–3, before P52's trajectory intervention. It is not a new independent seed or an assertion about P52 waves 4–6.
