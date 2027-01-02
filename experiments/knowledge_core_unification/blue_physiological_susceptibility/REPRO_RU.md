# Reproduction guide — BLUE physiological susceptibility

`aa05ed1` exact native source, latest common NKB3 `3cc645e`, Blue parent `7761775`. No private checkpoints, weights or raw per-cell traces in publication. Only disposable native/actual component safe fixture aggregates.

```
P=experiments/knowledge_core_unification
Q=$P/blue_physiological_susceptibility
PREV=$P/blue_adaptive_synaptic_readout
C=$P/blue_causal_temporal_integration
OLD=$P/blue_single_physical_window
export PYTHONPATH="$PWD:$PWD/$PREV/component:$PWD/$PREV/role_window:$PWD/$PREV/bridge:$PWD/$PREV/temporal_relational:$PWD/$C/native:$PWD/$Q/native:$PWD/$Q/component"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s "$Q/native" -p 'test_*.py' -v
python -m unittest discover -s "$Q/component" -p 'test_*.py' -v
for seed in 15623 15629; do xz -dc "$Q/native/$seed.json.xz" > "/tmp/suscept-$seed.json"; done
python "$Q/native/verify_suscept.py" /tmp/suscept-15623.json /tmp/suscept-15629.json --output /tmp/suscept-metrics.json
xz -dc "$Q/native/METRICS.json.xz" > /tmp/expected-suscept-metrics.json
cmp /tmp/suscept-metrics.json /tmp/expected-suscept-metrics.json
```

Full native runner commands in `native/REPORT_RU.md`, tokenizer exact pins in previous Blue/NKB3 report. Native source-marker instrumentation pin is tied to actual unchanged neuron.py code; no default path changes. Component reproduction commands in `component/REPORT_RU.md`. XZ is lossless, original source receipt SHA in `native/SOURCE_SHA256SUMS`, component RAW_SHA256SUMS; publication SHA256SUMS checks all release files. GPU not available, no claims for hardware energy or speed.
