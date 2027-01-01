# P61 reproduce

No patch to runtime/default. Use Blue donor `50f7642b8ca8b684d7ec0fff5fd993620686b342` (original G13h V2 sources and raw parts) and shared runtime from common `f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8` or compatible exact runtime digest verified by driver `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. The two typed basis files must be exactly from common Wave11; see `basis_bridge.py` pins. Public GPT2 vocab/merges hashes are checked by original acquired_position_runner. Keep original untouched; supply a **disposable** asset-root with public files only. Native CPU torch2.6.0+cpu, archive torch2.9.1+cpu; use one CPU thread and Python3.12.16 or compatible. Archive strict source normalization under torch2.6 can fail; exact reproduction verified with torch2.9.1, no tolerance relaxation.

```sh
E="$BLUE/experiments/knowledge_core_unification"
export PYTHONPATH="$REPO:$E/blue_hmce_engineering:$E/blue_hmce_native:$REPO/experiments/knowledge_core_unification/next_native:$E/blue_hmce_research"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# Set TMPDIR to an adequately sized writable volume; one live owner at a time.
python -m unittest -v test_relative_path test_phase_code
# Under CPU torch2.6.0+cpu:
python run.py --repo "$REPO" --blue "$BLUE" --assets "$ASSETS" --out p61_native.jsonl
# Immutable donor archive from the above Blue pin:
cat "$E"/blue_hmce_research/results/G13H_3669_V2_RAW.jsonl.gz.part* | gzip -d > g13h.jsonl
sha256sum g13h.jsonl # must be 82c050345d278c03586a7fd8cb43b1b2f151f31c9493df1ee7dc9721e638368c
# Under CPU torch2.9.1+cpu:
# For basis_bridge, put exact common Wave11 engineering files first if Blue differs.
python audit.py --archive g13h.jsonl --out archive_audit.json
python basis_bridge.py g13h.jsonl --out basis.json
# Under CPU torch2.6.0+cpu:
python audit.py --native p61_native.jsonl --archive-reference g13h.jsonl --out native_audit.json
python phase_audit.py p61_native.jsonl --qualified native_audit.json --out phase_audit.json
python compact.py --native p61_native.jsonl --qualified native_audit.json --compact compact.json.gz --out compact_replay.json
```

Published compressed audit files can be expanded locally without the full native raw run; compact verification replays actual prep input/path/physical/read receipt comparisons, not missing raw full-score arrays:
```sh
gzip -dc native_audit.json.gz > native_audit.json
cat compact.json.gz.part* > compact.json.gz
python compact.py --qualified native_audit.json --compact compact.json.gz --out compact_replay.json
```
The raw complete original actual run remains separate (SHA and measured size in report). Full score arrays and raw owner state are not shipped; all original arrays validated in full native audit. Compact inputs are synthetic/public experimental observations, not user data. No target response is used by path or phase codes.
