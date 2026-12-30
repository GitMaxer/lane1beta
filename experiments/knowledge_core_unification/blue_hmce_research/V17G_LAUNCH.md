# V17g reverse ordinary prospective native launch

Only after root allocates one actual owner slot and final source manifest review. Set the same `WORKSPACE` local root. Use exact original V17f native repo/asset/donor and frozen source paths; main unchanged.

```bash
ROOT="$WORKSPACE/lane1-multidimensional-blue"
E="$ROOT/experiments/knowledge_core_unification"
D="$E/blue_hmce_research"
S="$WORKSPACE/.venv-lane1-cpu/bin/python"
ASSETS=/tmp/lane1-ask-assets
DONOR="$WORKSPACE/lane1-ask-wave5-prep/phase"
OUT="$WORKSPACE/lane1-hmce-v17g/results"
export PYTHONPATH="$ROOT:$E/blue_hmce_engineering:$E/blue_hmce_research:$E/blue_hmce_native:$E/blue_hmce_relation_gate:$E/blue_hmce_address_provenance:$E/blue_hmce_pole_provenance"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$D" && sha256sum -c V17G_MANIFEST.sha256) || exit 1
"$S" "$D/run_reverse_stock_v17g.py" --repo "$ROOT" --assets "$ASSETS" --donor "$DONOR" --verify-only
```

Only with authorized free slot and immediate floor satisfied:

```bash
awk '/MemAvailable/{print; exit !($2>=3145728)}' /proc/meminfo || exit 1
mkdir -p "$OUT"
"$S" "$D/run_reverse_stock_v17g.py" --repo "$ROOT" --assets "$ASSETS" --donor "$DONOR" --run-mechanism-only --out "$OUT/3719-B192-A96.jsonl.gz" --seconds 2400 >"$OUT/3719-B192-A96.log" 2>&1
```

Independent no-owner replay:

```bash
"$S" "$D/audit_reverse_stock_v17g.py" "$OUT/3719-B192-A96.jsonl.gz" --out "$D/V17G_3719_AUDIT.json"
"$S" "$D/test_reverse_stock_v17g.py" --assets "$ASSETS"
```

Do not extend after negative strict B48 gate, change seed/schedule, or invoke conditional prior-pool fallback. Preserve full actual raw receipt and separate failures. Original V17f unchanged.
