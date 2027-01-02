# Validation
Pinned native source clean at 4aa429014f4a06ddc96b5140081389e98d477b6b. Python 3.12/PyTorch CPU with real public GPT-2 BPE. Environment from Wave 13; use its source/assets/dedicated dependency directories; no private data. From parent:
```bash
export PYTHONPATH="/path/pin:/path/public/deps:/path/pytest/deps:/path/codec/deps:$PWD/overnight-wave14-context-owner:$PWD/overnight-wave13-source-address:$PWD/overnight-wave12-ca3-competition:$PWD/overnight-wave09-structural-ingress"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd overnight-wave14-context-owner
python context_live.py --assets /path/assets --dir . --seeds 164 165 166
mkdir -p replay
python context_live.py --assets /path/assets --dir replay --seeds 164
python event_live.py --assets /path/assets --dir . --seed 168
python event_live.py --assets /path/assets --dir . --seed 169
python lifecycle.py --assets /path/assets --dir .
python batch_probe.py --assets /path/assets --dir .
python occurrence_probe.py --assets /path/assets --dir .
python occurrence_live.py --assets /path/assets --dir .
python check_public_bpe.py --assets /path/assets --dir .
python noise.py context_164.json context_165.json context_166.json --out noise_summary.json
python frontier_stress.py context_166.json --out frontier_stress.json
python summarize.py --dir .
python -m pytest -q -p no:cacheprovider test_conditional.py /path/pin/tests/test_dual_hippocampus.py /path/pin/tests/test_wave40_chemistry_receipts.py
python -m pytest -q -p no:cacheprovider test_frontier.py
python -m pytest -q -p no:cacheprovider test_event_receipt.py
python -m pytest -q -p no:cacheprovider test_actual.py
```

Actual first original seed164 executed before adding the native vote-ancestry observation; final script reproduces full instrumented version. Replay exactly matches all original data except the added evidence field; reproducing both identical instrumented versions gives the same underlying physical results. In later script revisions only explicit telemetry, count-only guard and summary diagnostics changed; no default runtime changes.
- Native dual hippocampus and chemistry receipts + focused conditional tests: 62 passed.
- Exact grouped factor search: 5 passed.
- Event interval validation: 6 passed.
- Actual archived receipt checks: 19 passed.
- **92 passed, 0 skipped, 0 failed** in final focused suites, pytest deprecation warning only.
Actual local archive hashes and published summary hashes are supplied. Full receipt data generated from synthetic inputs and public tokenizer assets, no external messages, paid resources or GPU use. Synthetic perturbation/scaling tests are clearly detached from real native physical tick counts.
