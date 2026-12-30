# G13h launch and replay (only after independent review and explicit owner slot)

Use the previously selected local workspace and pinned CPU environment. Set `WORKSPACE` to its root. The following command does not create any owner unless the final Python entrypoint is actually executed; check the frozen hashes and startup floor first. **Do not launch autonomously without root slot.**

```bash
ROOT="$WORKSPACE/lane1-multidimensional-blue"
E="$ROOT/experiments/knowledge_core_unification"
PIN="$WORKSPACE/lane1-shared-md4"
V="$WORKSPACE/.venv-lane1-cpu/bin/python"
D="$E/blue_hmce_research"
OUT="$WORKSPACE/lane1-hmce-g13h/results"
ASSETS=/tmp/lane1-ask-assets
(cd "$D" && sha256sum -c G13H_MANIFEST.sha256) || exit 1
awk '/MemAvailable/{print; exit !($2>=3145728)}' /proc/meminfo || exit 1
mkdir -p "$OUT"
export PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$V" "$D/run_g13h_factorial_native.py" --repo "$PIN" --assets "$ASSETS" --out "$OUT/3669.jsonl" >"$OUT/3669.log" 2>&1
```

Only after actual terminal, independently audit exact raw without creating a native owner:

```bash
"$V" "$D/audit_g13h_factorial_native.py" "$OUT/3669.jsonl" --out "$D/G13H_3669_AUDIT.json"
```

Offline source preflight (no native owner; write a fresh path and compare exact JSON):

```bash
"$V" "$D/check_g13h_inventory.py" --assets "$ASSETS" --out "$OUT/preflight_replay.json"
cmp "$D/G13H_OFFLINE_PREFLIGHT.json" "$OUT/preflight_replay.json"
```

Detached component/audit replay: unpack existing exact archived G13e3665v2 and G13d3663 receipts (or use retained original native raw as shown) and verify their manifest SHA before running:

```bash
"$V" "$D/test_chronology_motor_factorial.py"
"$V" "$D/test_audit_g13h_factorial_native.py" --archive "$WORKSPACE/lane1-hmce-g13e/results/3665.v2.jsonl" --target-free "$WORKSPACE/lane1-hmce-g13d/results/3663.jsonl"
```

No network/paid/GPU owner, no default/main change. Runtime and source pin JSON validated in runner before native owner. Preserve any refused/failed actual raw separately; no outcome tuning. All actual native results still prospective until launch.
