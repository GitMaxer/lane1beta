# Exact prospective invocation (only after reserved owner slot)

```bash
ROOT=/workspace/scratch/e0e95cdc6630/lane1-multidimensional-blue
E=$ROOT/experiments/knowledge_core_unification
PIN=/workspace/scratch/e0e95cdc6630/lane1-shared-md4
V=/workspace/scratch/e0e95cdc6630/.venv-lane1-cpu/bin/python
D=$E/blue_hmce_research
OUT=/workspace/scratch/e0e95cdc6630/lane1-hmce-g13c/results
mkdir -p "$OUT"
(cd "$D" && sha256sum -c G13C_MANIFEST.sha256)
PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$V" "$D/run_g13c_native.py" --repo "$PIN" --assets /tmp/lane1-ask-assets --out "$OUT/3659.jsonl" >"$OUT/3659.log" 2>&1
PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$V" "$D/audit_g13c_native.py" "$OUT/3659.jsonl" --out "$OUT/3659.audit.json"
```

Pinned runtime first, Blue helper last (actual known G10b mechanical import dependency). Existing G13b assets SHA checked in baseline. Exact independent audit before publication. No owner unless slot, no extra owner or paid resource. Preserve terminal/failure raw and log; no seed/gate tuning after first outcomes.
