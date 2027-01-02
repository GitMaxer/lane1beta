# Wave 15 validation/reproduction
Native clean pin 4aa429014f4a06ddc96b5140081389e98d477b6b, public GPT-2 assets as Wave 13; CPU Torch/BLAS single thread. No archived opaque trace upload, full actual run JSON remains on research computer. The research scripts reuse Wave09, Wave12, Wave13 and Wave14 helpers; native source is never edited. From workspace root, set PYTHONPATH with dependency directories and those reports (env.sh illustrates the local invocation). 
```bash
python control.py --assets /path/assets --dir . --seed 175
python control.py --assets /path/assets --dir . --seed 176
python live.py --assets /path/assets --dir . --seed 175
python live.py --assets /path/assets --dir . --seed 176
python live.py --assets /path/assets --dir . --seed 177 --scope joint
python live.py --assets /path/assets --dir . --seed 178
python live.py --assets /path/assets --dir . --seed 179 --event-mode
python live.py --assets /path/assets --dir headcal --seed 175 --head-cal
python retention.py --assets /path/assets --dir .
python restricted_probe.py live_175.json live_178.json live_179.json --out restricted_probe.json
python credit_probe.py --assets /path/assets --dir . --seed 175
python credit_probe.py --assets /path/assets --dir . --seed 176
# Calibration only 175, three partial alpha values. Save fixed .75 selection based on six exact 2-token controls.
python credit_probe.py --assets /path/assets --dir . --seed 175 --alpha .25
python credit_probe.py --assets /path/assets --dir . --seed 175 --alpha .5
python credit_probe.py --assets /path/assets --dir . --seed 175 --alpha .75
python credit_probe.py --assets /path/assets --dir . --seed 176 --alpha .75
python credit_probe.py --assets /path/assets --dir . --seed 176 --alpha .5
python credit_probe.py --assets /path/assets --dir . --seed 175 --restore-current
python credit_probe.py --assets /path/assets --dir . --seed 176 --restore-current
python credit_probe.py --assets /path/assets --dir . --seed 180 --alpha 0
python credit_probe.py --assets /path/assets --dir . --seed 180 --restore-current
python credit_role.py --assets /path/assets --dir . --seed 175
python credit_role.py --assets /path/assets --dir . --seed 176
python credit_role.py --assets /path/assets --dir . --seed 180 --event-mode
python summarize.py --dir .
python followups.py --dir .
python credit_excerpt.py --dir .
python -m pytest -q -p no:cacheprovider test_head.py /path/pin/tests/test_tdr_vote_provenance.py /path/pin/tests/test_mesh_source_reliability_contract.py
python -m pytest -q -p no:cacheprovider test_credit.py
python -m pytest -q -p no:cacheprovider test_actual.py
```
Original standalone controls175/176 predate compact training instrumentation (full output logits originally retained locally). Instrumented replay has all 20 recorded first-step comparisons and native training status/clock receipts exactly matching originals. Subsequent code revisions preserve existing route except the explicitly declared experimental arms. Incomplete full-matrix Python list instrumentation attempts exhausted memory and are excluded from completed archive tick counts; replaced with verified full-rank scores and three tracked supervised weight columns. No unsupported class dropped at inference.

Final focused runs: 33 passed native/head; 8 passed credit/centering; 22 passed archived actual receipts = 63 passes, no skips/failures. The final receipt suite includes disjoint actual public event interval transfer, prior content credit preservation and complete word/EOS decisions, not simply recall. Earlier incomplete OOM attempts excluded as stated. Cross-seed exact recorded comparisons are separate from synthetic detached fixed-read centering.
