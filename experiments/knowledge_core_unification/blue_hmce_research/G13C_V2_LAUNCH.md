# Exact G13c v2 launch (fresh seed3659; only reserved owner)

```bash
ROOT=/workspace/scratch/e0e95cdc6630/lane1-multidimensional-blue
E=$ROOT/experiments/knowledge_core_unification
PIN=/workspace/scratch/e0e95cdc6630/lane1-shared-md4
V=/workspace/scratch/e0e95cdc6630/.venv-lane1-cpu/bin/python
D=$E/blue_hmce_research
OUT=/workspace/scratch/e0e95cdc6630/lane1-hmce-g13c/results
mkdir -p "$OUT"
(cd "$D" && sha256sum -c G13C_MANIFEST.sha256 && sha256sum -c G13C_V2_MANIFEST.sha256)
PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$V" "$D/run_g13c_native_v2.py" --repo "$PIN" --assets /tmp/lane1-ask-assets --out "$OUT/3659.jsonl" >"$OUT/3659.log" 2>&1
PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$V" "$D/audit_g13c_native_v2.py" "$OUT/3659.jsonl" --assets /tmp/lane1-ask-assets --preflight "$OUT/3659.v2_preflight.json" --out "$OUT/3659.audit.json"
```
