# Verification

- **86 passed** focused native chemistry/time/receiver suite: `test_v20_chemistry_i08_regressions.py`, `test_wave36_chemistry_boundary.py`, `test_wave39_chemistry_clock_transactions.py`, `test_wave40_chemistry_receipts.py`.
- **12 passed** actual native archive checks `test_archive.py` across three completed runs, 306 public test queries: exact source prep, same owner and raw history, actual full-vocab projection and transfer, observed simulated ACh pulse and actual first cortex receiver, dynamic gain equal to measured ACh×.5, exact inactive cue control, stable prior full state/weight replay. Total **98 focused final passes**.
- Initial receiver hook asserted all integrated clocks equal *inside* the actual cortical step, which is not the completed tick boundary. Corrected observer to record actual chemical tick & pre-cortex tick, preserving exact finished tick checks in native role query. Full three reruns pass; none of the initial failed executions counted.

CPU one-thread OMP/MKL/OpenBLAS. Public GPT2 assets and pinned source identified in Wave19. Native chemical state altered only inside actual rollback query, no external physiological intervention or live production source change.

```bash
source overnight-wave23-chem-role-gain/env.sh
for seed in 193 194; do
  python overnight-wave23-chem-role-gain/chem_run.py --assets lane-web-r2-assets --dir overnight-wave23-chem-role-gain --prior overnight-wave17-response-span --role-prior overnight-wave19-role-witness --drift-prior overnight-wave22-plasticity-localization --seed "$seed"
done
python overnight-wave23-chem-role-gain/chem_run.py --assets lane-web-r2-assets --dir overnight-wave23-chem-role-gain --prior overnight-wave17-response-span --role-prior overnight-wave19-role-witness --drift-prior overnight-wave22-plasticity-localization --seed 180 --public-events
python overnight-wave23-chem-role-gain/summarize.py overnight-wave23-chem-role-gain
python -m pytest -q overnight-wave23-chem-role-gain/test_archive.py
```

Full local three raw receipts SHA256 identified; transparent summary/excerpts only. This is a staged research result, not a production patch or default.
