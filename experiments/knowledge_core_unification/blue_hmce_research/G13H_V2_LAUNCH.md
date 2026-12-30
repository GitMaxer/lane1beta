# G13h v2 mechanical receipt-only replay

Only after explicit reserved owner slot and exact v2 frozen source pins. Set `WORKSPACE` to the same local workspace root. No concurrent additional owner.

```bash
ROOT="$WORKSPACE/lane1-multidimensional-blue"
E="$ROOT/experiments/knowledge_core_unification"
PIN="$WORKSPACE/lane1-shared-md4"
V="$WORKSPACE/.venv-lane1-cpu/bin/python"
D="$E/blue_hmce_research"
OUT="$WORKSPACE/lane1-hmce-g13h/results"
ASSETS=/tmp/lane1-ask-assets
(cd "$D" && sha256sum -c G13H_MANIFEST.sha256 && sha256sum -c G13H_3669_INITIAL_FINAL_MANIFEST.sha256 && sha256sum -c G13H_V2_MANIFEST.sha256) || exit 1
awk '/MemAvailable/{print; exit !($2>=3145728)}' /proc/meminfo || exit 1
export PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$V" "$D/run_g13h_factorial_native_v2.py" --repo "$PIN" --assets "$ASSETS" --out "$OUT/3669.v2.jsonl" >"$OUT/3669.v2.log" 2>&1
```

Independent audit after terminal (no native owner):

```bash
"$V" "$D/audit_g13h_factorial_native_v2.py" "$OUT/3669.v2.jsonl" --initial-raw "$OUT/3669.jsonl" --out "$D/G13H_3669_V2_AUDIT.json"
"$V" "$D/test_normalize_g13h_receipt_v2.py" --archive "$OUT/3669.jsonl"
```

Original raw/log intact, no actual native retry until authorization. Same 1800s/2.8GiB guard, fixed source/seed/conditions; no paid resources, no main/default change.
