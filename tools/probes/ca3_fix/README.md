# CA3 Fix experimental lane (#44)
[Issue #44](https://github.com/GitMaxer/lane1beta/issues/44). Current branch base main `a352312e1feddc8a0db04be4af42655a156bafc4`; historical independent verification remains in [Ask-to-Test](https://github.com/GitMaxer/lane1beta/tree/47014875beff9c2cb00d896add96285bd4d01190/ask-to-test/native-ca3-solutions). Older stock source qualified at `5efa67e`; current source includes native apical/last-active credit, ownership guard and scalar preflight changes. Treat the current-base comparison as a new qualification, not an assumed byte-identical physical replay.

## First candidate
[Preregistered current-base stock vs B-only projected readout update](preregistration.md). Experimental training-only feature span derived from actual eventful prior A native projector writes, no external W fitting or heldout labels. Restrict B write direction only, upstream native credit remains intact. Full-vocabulary protected score audit and actual free learned EOS/availability/retention. This probe does **not** change default source policy. Algebra microtest passed and all four matched current-base CPU arms completed. [Actual 2×2 result and raw receipts](results/current-base-balanced): projected W improved A retention 2/8→5/8; combined existing B-only E/T/Mesh/router write scope reached 6/8; B remains 0/8. No default activation.

### Reproduce (CPU, free public synthetic assets)
From this branch's repository root, with the normal CPU dependencies and public official GPT2 vocab & merges installed under `ASSET_ROOT/data/gpt2`, run each arm separately with one CPU thread:
```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD
P=tools/probes/ca3_fix
python "$P/test_projector_guard.py"
python "$P/linux_guard_480.py" python -u "$P/candidate.py" stock stock-projector.jsonl "$P/experiment_order.py" stock-trace.jsonl "$P/driver_order.py" --assets "$ASSET_ROOT" --seed 1877 --panel short --order balanced_colors > stock-native.jsonl
python "$P/linux_guard_480.py" python -u "$P/candidate.py" project project-projector.jsonl "$P/experiment_order.py" project-trace.jsonl "$P/driver_order.py" --assets "$ASSET_ROOT" --seed 1877 --panel short --order balanced_colors > project-native.jsonl
python "$P/analyze.py" stock-native.jsonl stock-trace.jsonl > stock-summary.json
python "$P/analyze.py" project-native.jsonl project-trace.jsonl > project-summary.json
```
Keep exact source pin, no paid resources, no private/master checkpoints, no main modifications. 
