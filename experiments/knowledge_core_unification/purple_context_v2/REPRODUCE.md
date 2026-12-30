# Reproduce P02
Exact public source/CPU runtime and dependencies identical to Purple P01
(`../purple_context_v1/DEPS.json` and REPRODUCE.md). Git receiver commit
4aa429014f4a06ddc96b5140081389e98d477b6b, aggregate
87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71.
Python 3, PyTorch 2.9.1+cpu, exact GPT2 vocabulary and merges. No network
fetch in code. The source bank and model are created fresh in temporary
dirs; no external checkpoint or production runtime changes. All experiments
are controlled synthetic language fixtures; no natural-corpus claim.

From this directory, prepare exact local dependencies as P01 documents.
```sh
export PYTHONPATH="/tmp/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
mkdir -p raw_reproduced
# Initial integration smoke (excluded from primary totals).
python run.py --seed 4021 --mode context --assets "$ASSETS" --out raw_reproduced/smoke.json --smoke
# Fresh, independent arm processes, identical seed within each triplet.
for seed in 4021 4023; do
 for mode in off context sham; do
  python run.py --seed "$seed" --mode "$mode" --assets "$ASSETS" --out "raw_reproduced/${seed}_${mode}.json"
 done
done
python audit.py raw_reproduced --assets "$ASSETS" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit.py
python diagnostic.py --assets "$ASSETS" --prior raw_reproduced/4021_context.json --out raw_reproduced/early_diag.json
python summarize_diagnostic.py raw_reproduced/early_diag.json --out diagnostic_summary_reproduced.json
```
Only summary and aggregate metrics are published. Raw read/score/state
digests and per-frame training receipts are stored locally for the direct
audit; no model weights or raw states are included in Git. Diagnostic
columns and reads are held only in-memory to derive scalar contrasts and
are never exported or applied to an owner. Exact native owner rollback,
source lease validity, full output width, original output tensor equality
to read×W and physical tick chronology checked at native invocation.
No raw target-token trace publication. Independent verifier recalculates
synthetic ground truth token IDs from exact GPT2 vocab, native decisions,
gate, lesson schedule, receipt counts and pair comparisons; cannot reconstruct
native full score vectors without a genuine runtime replay.
