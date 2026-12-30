# Prospective exact G15b fresh3661 entry (reserved owner only)

```bash
ROOT=/workspace/scratch/e0e95cdc6630/lane1-multidimensional-blue
E=$ROOT/experiments/knowledge_core_unification
PIN=/workspace/scratch/e0e95cdc6630/lane1-shared-md4
V=/workspace/scratch/e0e95cdc6630/.venv-lane1-cpu/bin/python
D=$E/blue_hmce_apical_onset
OUT=/workspace/scratch/e0e95cdc6630/lane1-hmce-g15b/results
mkdir -p "$OUT"
(cd "$D" && sha256sum -c G15B_COMPONENT_MANIFEST.sha256 && sha256sum -c G15B_NATIVE_MANIFEST.sha256)
PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$E/blue_hmce_relation_gate:$E/blue_hmce_pole_provenance:$E/blue_hmce_address_provenance:$PIN/experiments/knowledge_core_unification/next_native:$E/blue_hmce_research:$D:$ROOT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$V" "$D/run_g15b_centered_native.py" --repo "$PIN" --assets /tmp/lane1-ask-assets --out "$OUT/3661.jsonl" >"$OUT/3661.log" 2>&1
PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$E/blue_hmce_relation_gate:$E/blue_hmce_pole_provenance:$E/blue_hmce_address_provenance:$PIN/experiments/knowledge_core_unification/next_native:$E/blue_hmce_research:$D:$ROOT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$V" "$D/audit_g15b_centered_native.py" "$OUT/3661.jsonl" --out "$OUT/3661.audit.json"
```
