# Exact prospective mechanical v2 same fresh3665 (reserved owner only)

```bash
: "${WORKSPACE:?set WORKSPACE to the selected shared checkout parent}"
ROOT="$WORKSPACE/lane1-multidimensional-blue"
E="$ROOT/experiments/knowledge_core_unification"
PIN="$WORKSPACE/lane1-shared-md4"
V="$WORKSPACE/.venv-lane1-cpu/bin/python"
D="$E/blue_hmce_research"
OUT="$WORKSPACE/lane1-hmce-g13e/results"
(cd "$D" && sha256sum -c G13E_MANIFEST.sha256 && sha256sum -c G13E_V2_MANIFEST.sha256)
PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$V" "$D/run_g13e_native_v2.py" --repo "$PIN" --assets /tmp/lane1-ask-assets --out "$OUT/3665.v2.jsonl" >"$OUT/3665.v2.log" 2>&1
PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$V" "$D/audit_g13e_native_v2.py" "$OUT/3665.v2.jsonl" --initial-raw "$OUT/3665.jsonl" --out "$OUT/3665.v2.audit.json"
```
