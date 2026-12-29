# Reproduction
Use clean pin 4aa429014f4a06ddc96b5140081389e98d477b6b, public GPT-2 BPE assets (hashes in probe.py), CPU torch 2.16; set PYTHONPATH to pinned source, wave11 directory (fixtures/heldout), known installed dependencies, OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1, PYTHONDONTWRITEBYTECODE=1. No GPU or user account. Run wave12 scripts from the containing workspace. DIR points to wave12 output folder.

```bash
python probe.py --source "$SOURCE" --assets "$ASSETS" --dir "$DIR"
python followup.py "$DIR"/{cal_135,cal_136,held_137,held_138}.json --out "$DIR/followup_full.json"
python historical.py "$DIR"/{cal_135,cal_136,held_137,held_138}.json --out "$DIR/historical_full.json"
python drift.py --assets "$ASSETS" --dir "$DIR"
python relay_factors.py --assets "$ASSETS" --dir "$DIR"
python trn_factor.py --dir "$DIR"
python grid_sensitivity.py --dir "$DIR"
python shadow.py --assets "$ASSETS" --dir "$DIR"
python live.py --assets "$ASSETS" --dir "$DIR"
python scale_reference.py --assets "$ASSETS" --dir "$DIR"
python summarize.py
```

Actual native code and receipt tests:
- 42 passed: test_competition.py, native tests/test_ca3_batch.py, test_hippocampus_audit_fixes.py, test_cam_native_ca3_frontier.py.
- 4 passed: test_shadow.py.
- 10 passed: test_actual_receipts.py (actual archived physical writer, relay, live gate and neurogenesis receipt validation).
- 56 passed: test_grid.py, native test_dual_hippocampus.py, test_integrated_hippocampus.py.
- Total112 focused/native/receipt test passes. Some native suite overlaps historical runs; no full CI claim. Warnings only.

Initial drift local reproduction harness was corrected to mirror the native float32 clamp of ACh before scaling the cue; the failed partial run is excluded. All final receipts complete, actual clocks, native owner/address checks, recurrence and local feedforward parity asserted. Trace vectors, full receipt JSONs and additional detached evaluations remain local with transparent SHA-256 manifest. Published summaries and selected trace facts contain no opaque compressed data.
