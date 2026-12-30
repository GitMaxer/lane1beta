# Fresh 3667 source-aware marker motor actual diagnostic — reserved owner only

```bash
ROOT=${WORKSPACE:?set WORKSPACE to workspace root}/lane1-multidimensional-blue
E=$ROOT/experiments/knowledge_core_unification
PIN=$WORKSPACE/lane1-shared-md4
V=$WORKSPACE/.venv-lane1-cpu/bin/python
D=$E/blue_hmce_research
OUT=$WORKSPACE/lane1-hmce-g13f/results
mkdir -p "$OUT"
(cd "$D" && sha256sum -c G13F_MANIFEST.sha256)
export PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$V" "$D/run_g13f_marker_native.py" --repo "$PIN" --assets /tmp/lane1-ask-assets --out "$OUT/3667.jsonl" >"$OUT/3667.log" 2>&1
"$V" "$D/audit_g13f_marker_native.py" "$OUT/3667.jsonl" --vocab /tmp/lane1-ask-assets/data/gpt2/vocab.json --out "$OUT/3667.audit.json"
```

Guard start ≥3 GiB available; active ≥1.5 GiB and RSS≤2,936,012KiB, ≤1800s. Exact separate owner only after explicit reserved slot. Refusal/partial raw preserve, no threshold/seed change. This is safe read-only marker transport contrasted against genuine same-angle controls; not active phase/sample answer suggestions or native learning.
