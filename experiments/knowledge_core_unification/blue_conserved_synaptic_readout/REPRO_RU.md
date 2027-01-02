# Reproduction guide — BLUE conserved synaptic readout

Pinned physical source aa05ed1, shared NKB3 3cc645e, previous Blue 3ea5393. Merge is additive on Blue; no default runtime changes. Exact GPT2 tokenizer pins from previous Blue source `SOURCE_PINS` and current NKB3 report. Independent native receipt verifiers run on actual published aggregate bytes, not private checkpoint.

```
P=experiments/knowledge_core_unification
Q=$P/blue_conserved_synaptic_readout
PREV=$P/blue_adaptive_synaptic_readout
C=$P/blue_causal_temporal_integration
OLD=$P/blue_single_physical_window
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/$PREV/component:$PWD/$PREV/role_window:$PWD/$PREV/bridge:$PWD/$PREV/temporal_relational:$PWD/$C/temporal:$PWD/$C/native:$PWD/$Q/component:$PWD/$Q/contract:$PWD/$Q/temporal:$PWD/$Q/native:$PWD/$Q/multi"
for d in component contract temporal native multi; do python -m unittest discover -s "$Q/$d" -p 'test_*.py' -v || exit; done
python "$Q/contract/aggregate_credit_audit.py" "$P/nkb3_unified/aggregate.json" --output /tmp/aggregate_credit_audit.json
python "$Q/component/branch_competition.py" "$OLD/receipts" --output /tmp/branch_competition.json
python "$Q/component/mesh_event_integration.py" "$OLD/receipts" --output /tmp/mesh_event_integration.json
# Native reports include actual runner commands and exact verifier parameters.
for seed in 15611 15613; do xz -dc "$Q/native/$seed.json.xz" > "/tmp/n-$seed.json"; done
python "$Q/native/verify_conserved.py" /tmp/n-15611.json /tmp/n-15613.json --output /tmp/native-conserved-metrics.json
for seed in 15617 15619; do xz -dc "$Q/multi/$seed.json.xz" > "/tmp/m-$seed.json"; done
python "$Q/multi/verify_multi.py" /tmp/m-15617.json /tmp/m-15619.json --output /tmp/native-multi-metrics.json
```

Published XZ receipts are lossless original JSON; `SOURCE_SHA256SUMS` for original native JSON, `SHA256SUMS` for release bytes. Private owner/weights absent. `temporal/REPORT_RU.md` specifies source-directory options for the four synthetic stages and archived-tape arithmetic, no native ticks.
