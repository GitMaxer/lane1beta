# Exact prospective G13d seed3663 launch (reserved owner only)

```bash
ROOT=${WORKSPACE:?set WORKSPACE to the local workspace root}/lane1-multidimensional-blue
E=$ROOT/experiments/knowledge_core_unification
PIN=${WORKSPACE:?set WORKSPACE to the local workspace root}/lane1-shared-md4
V=${WORKSPACE:?set WORKSPACE to the local workspace root}/.venv-lane1-cpu/bin/python
D=$E/blue_hmce_research
OUT=${WORKSPACE:?set WORKSPACE to the local workspace root}/lane1-hmce-g13d/results
mkdir -p "$OUT"
(cd "$D" && sha256sum -c G13D_MANIFEST.sha256)
PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$V" "$D/run_g13d_native.py" --repo "$PIN" --assets /tmp/lane1-ask-assets --out "$OUT/3663.jsonl" >"$OUT/3663.log" 2>&1
PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$V" "$D/audit_g13d_native.py" "$OUT/3663.jsonl" --out "$OUT/3663.audit.json"
```
