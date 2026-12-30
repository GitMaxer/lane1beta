# R20 prospective source-only trajectory qualification

Set `WORKSPACE` local workspace root. Only one actual owner, after explicit root approval and exact frozen manifest review. No permissions escalation beyond authorized research output, no repeated seed or conditional scope changes.

```bash
ROOT="$WORKSPACE/lane1-multidimensional-blue"
E="$ROOT/experiments/knowledge_core_unification"
PIN="$WORKSPACE/lane1-shared-md4"
V="$WORKSPACE/.venv-lane1-cpu/bin/python"
D="$E/blue_hmce_research"
OUT="$WORKSPACE/lane1-hmce-r20/results"
ASSETS=/tmp/lane1-ask-assets
export PYTHONPATH="$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
(cd "$D" && sha256sum -c R20_MANIFEST.sha256) || exit 1
"$V" -B "$D/run_repeated_transition_r20.py" --repo "$PIN" --assets "$ASSETS" --verify-only
```

Only after reserved slot and immediate guard passes:

```bash
awk '/MemAvailable/{print; exit !($2>=3145728)}' /proc/meminfo || exit 1
mkdir -p "$OUT"
"$V" -B "$D/run_repeated_transition_r20.py" --repo "$PIN" --assets "$ASSETS" --out "$OUT/3671.jsonl" >"$OUT/3671.log" 2>&1
```

Independent no-owner audit after terminal:

```bash
"$V" -B "$D/audit_repeated_transition_r20.py" "$OUT/3671.jsonl" --out "$D/R20_3671_AUDIT.json"
"$V" -B "$D/test_repeated_transition_r20.py"
```

Original raw/log intact, no native retry on gate failure; exact receipts. Component fixtures no owner. Any source/pair/sham ambiguity abstain. No efficacy claim, no changes main/default.
