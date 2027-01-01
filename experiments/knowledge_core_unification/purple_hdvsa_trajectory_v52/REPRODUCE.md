# Reproduce
Get exact pinned Purple research code plus common experiment helper/runtime tree into compatible checkout. See P19/P27 reproduction, public assets SHA in acquired_position_runner. Keep actual helper path hashes and runtime digest enforced by original driver. Python 3.12 with CPU torch2.6.0+cpu used for this independent experiment, prior P19 used 2.9.1; do not compare exact older outcomes.
```sh
export C="$REPO/experiments/knowledge_core_unification"
export PYTHONPATH="$C/relation_native:$C/native_pilot:$C/pole_reader:$C/pole_writer:$C/pole_witness:$C/context_transport:$C/fact_trace_bank:$C/relation_edge_index:$C/relation_panel:$C/relation_fact_proposal:$C/next_native:$REPO"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$C/purple_hdvsa_trajectory_v52"
python -m unittest -v test_trajectory
mkdir -p raw_reproduced
for mode in repeat context sham; do
 python -u run.py --seed 2963 --credit dose --mode "$mode" --repo "$REPO" --assets "$ASSETS" --out "raw_reproduced/$mode.json"
done
python qualification.py raw_reproduced/repeat.json raw_reproduced/context.json raw_reproduced/sham.json --out summary.json
```
No remote runs or default changes. Each arm uses authentic disposable Flat state from the same frozen source/corpus schedule; comparisons are rejected if A3 actual owner/read/score signatures do not agree. Raw native archives locally generated, not required as committed inputs. The fixture test may point P52_NATIVE_FLAT at the exact pinned flat.py if the test is outside a checkout.

To reproduce the published diagnostic without retraining:
```sh
python qualification.py raw_final/repeat.json.gz raw_final/context.json.gz raw_final/sham.json.gz --out replay.json
cmp summary.json replay.json
python qualification.py raw_final/repeat.json.gz raw_final/context.json.gz raw_final/sham.json.gz --out strict.json --strict  # expected nonzero: real failed owner/content gate
```
If temporary backup volumes are small, set `TMPDIR` to a writable adequately sized volume before any native run; the first attempt failed ENOSPC before intervention and was not counted.
