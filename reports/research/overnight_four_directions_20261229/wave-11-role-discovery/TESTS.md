# Reproduction and test matrix
Pinned source 4aa429014f4a06ddc96b5140081389e98d477b6b; native source SHA as in receipts. Source is a clean checkout, not the candidate's wider project. Public GPT-2 assets use SHA-256 vocab 196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783 and merges 1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5. Python CPU torch 2.16; one thread for Torch/OMP/MKL/OpenBLAS. Use PYTHONPATH referring to checkout and installed dependencies, run from the wave directory. No GPU. probe.py verifies pin and assets, native state restored per read.

```bash
python probe.py --source "$SOURCE" --assets "$ASSETS" --out receipt.json --seeds 135 136
python probe.py --source "$SOURCE" --assets "$ASSETS" --out heldout_receipt.json --seeds 137 138 --fixture heldout --mode native --kinds supported ambiguous known unrelated negated reversed_local_order
python probe.py --source "$SOURCE" --assets "$ASSETS" --out cross_base_native.json --seeds 135 --fixture base --mode native --kinds supported ambiguous known
python probe.py --source "$SOURCE" --assets "$ASSETS" --out cross_heldout_consistent.json --seeds 137 --fixture heldout --mode consistent --kinds supported ambiguous known
python probe.py --source "$SOURCE" --assets "$ASSETS" --out priority_receipt.json --seeds 142 --fixture base --mode consistent --kinds supported ambiguous unrelated --arms stock priority guard
python admission_probe.py --assets "$ASSETS" --out admission.json
python eviction.py --assets "$ASSETS" --out eviction.json
python summarize.py
python discovery_variants.py receipt.json heldout_receipt.json > discovery_full_local.json
python hash_fields.py receipt.json heldout_receipt.json > hash_metrics.json
python perf.py > perf.json
```
Original base run was executed before adding the optional mode/fixture metadata and priority arm flags; defaults and measured operation are the same in consolidated reproducible script. Receipt JSONs retained locally with manifest, not uploaded opaque. Full replay results are not semantic benchmark.

Focused original native test runs:
- 73 passed: test_frame.py + native test_v21_role_accumulation.py, test_role_query_parity.py, test_v25_dialogue_generalization_contracts.py.
- 42 passed: test_heldout.py.
- 9 passed: test_merge_policy.py (final refinement; previous 8-test run not counted twice).
- 5 passed: test_hash_variants.py (final; initial harness omitted zero context fields and erroneously assumed short competitor included; corrected and replayed).
- 69 passed plus 1 unchanged native failure: **patched** test_explicit_role_precedence.py, test_v21_role_accumulation.py, test_v25_dialogue_generalization_contracts.py, test_role_query_parity.py, test_role_spans.py, test_role_stability.py, test_v22_run_ziwago_v19.py.
- Baseline verification: unchanged pin reproduces test_v22_run_ziwago_v19.py::test_genesis_response_forwards_generation_options, same extra mesh_recovery_extra_windows=0 in call. Not a candidate regression. Not counted as pass.

Candidate test:
```bash
# Use separate candidate checkout, or apply explicit-span-priority.patch to a clean pin.
PYTHONPATH="$CANDIDATE:$DEPS" python candidate_probe.py --assets "$ASSETS" --baseline priority_receipt.json --out candidate_receipt.json
```
Candidate patch branch exact 4b723f59795bcf71ffe4aaf639184795e1d0e712. Native candidate runtime SHA-256 8a8eb0a7b55bd7f84a52ca9facb0e5d943cda59a59d6a2f7bf57a4f4bdf564c8. Original failed pilot and first candidate receipt comparison harness (tuple vs JSON list) excluded; candidate rerun compared JSON-normalized exact receipts and physical hashes. No learned quality claim.
