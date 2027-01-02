# Reproduction
Clean native pin 4aa429014f4a06ddc96b5140081389e98d477b6b; public GPT-2 BPE assets (hashes in wave12 probe), one CPU thread (Torch/OMP/MKL/OpenBLAS), PYTHONDONTWRITEBYTECODE=1. PYTHONPATH includes pinned source, wave12-ca3-competition, wave09-structural-ingress (layout.py/detail.py), wave11-role-discovery (fixtures/heldout), known installed deps. DIR is wave13. The actual source and prior wave outputs remain unchanged.

```bash
python scale_capture.py --assets "$ASSETS" --dir "$DIR"
python oracle.py "$DIR"/address_scale_{153,154}.json --out "$DIR/oracle.json"
python router.py "$DIR"/address_scale_{153,154}.json --out "$DIR/router.json"
python multiview.py "$DIR"/address_scale_{153,154}.json --out "$DIR/multiview.json"
python structural.py --assets "$ASSETS" --dir "$DIR"
python segmentation.py --assets "$ASSETS" --dir "$DIR"
python live_structural.py --assets "$ASSETS" --dir "$DIR"
python ledger_probe.py --assets "$ASSETS" --dir "$DIR"
python ledger_live.py --assets "$ASSETS" --dir "$DIR"
python packed_probe.py --assets "$ASSETS" --dir "$DIR"
python packed_stress.py --dir "$DIR"
python packed_live.py --assets "$ASSETS" --dir "$DIR"
python mutable_probe.py "$DIR"/address_scale_{153,154}.json --out "$DIR/mutable.json"
python summarize.py
```

Actual tests:
- 27 passed: test_oracle.py plus native test_hippocampus_audit_fixes.py and test_cam_native_ca3_frontier.py.
- 5 passed: test_multiview.py.
- 6 passed: test_packed.py.
- 3 passed: test_mutable.py.
- 10 passed: test_actual.py (qualified archived actual receipts).
- 51 passed, no new failures. Separate 26 actual native lifecycle checks, 930 exact incremental radius queries, 112 stale epochs, 64 byte segmentation parity assertions, 60 native oracle output parity checks; not counted as independent pytest passes.
A first incomplete live-structural setup was stopped before qualification to correct diagnostic supporting-shard counts, excluded from qualified totals. No full CI or GPU. Later function signature adds optional strict byte ledger and packed guard; earlier live captures are the actual prior equivalent dual/ID receipt scope, packed captures explicitly label the alternative full-code scorer. 
Full raw receipt JSONs retained locally with SHA-256 manifest; only transparent summaries, scripts and selected examples published. No opaque compressed payloads.
