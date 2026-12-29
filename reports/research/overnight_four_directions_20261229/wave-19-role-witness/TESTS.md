# Final checks

Pinned source, GPT2 public assets (`vocab.json` SHA256 `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783`, `merges.txt` SHA256 `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5`) and prior Wave17 exact qualified baseline archive. CPU, one-thread OMP/MKL/OpenBLAS. No GPU or external system used.

- Native focused suite: `test_role_event_binding.py`, `test_role_spans.py`, `test_role_query_parity.py`, `test_contextual_adaptation.py`, `test_dual_hippocampus.py`: **50 passed**.
- Final research suite, `WAVE19_RECOVERY=1 python -m pytest -q overnight-wave19-role-witness/test_frame.py overnight-wave19-role-witness/test_template.py overnight-wave19-role-witness/test_archive.py`: **71 passed**, including 47 exact grammar/invalid receipt/independent observations cases, 4 template diagnostics, 18 actual archive checks and 2 exact recovery replay checks. No skips or final failures. Total 121 focused final passes. Initial test fixture encoded raw bytes rather than actual GPT2 byte-alphabet strings; fixed fixture and reran. No native production defect inferred from that fixture. Initial observer's single-transfer assertion corrected to exact final transfer match (retains all intermediate transfers); no data from failed attempts counted.

Reproduce from repository research checkout with pinned source and preceding research files/assets available in paths declared by `env.sh` (adapt paths for a different machine). From workspace root:

```bash
source overnight-wave19-role-witness/env.sh
for seed in 193 194; do
  python overnight-wave19-role-witness/run.py --assets lane-web-r2-assets --dir overnight-wave19-role-witness --prior overnight-wave17-response-span --seed "$seed"
  python overnight-wave19-role-witness/run.py --assets lane-web-r2-assets --dir overnight-wave19-role-witness --prior overnight-wave17-response-span --seed "$seed" --recovery-panel
done
python overnight-wave19-role-witness/history_run.py --assets lane-web-r2-assets --dir overnight-wave19-role-witness --prior overnight-wave17-response-span --seed 193
python overnight-wave19-role-witness/history_run.py --assets lane-web-r2-assets --dir overnight-wave19-role-witness --prior overnight-wave17-response-span --seed 180 --public-events
python overnight-wave19-role-witness/template_audit.py overnight-wave19-role-witness
python overnight-wave19-role-witness/summarize.py overnight-wave19-role-witness/{role_193,role_194,history_193,history_180_public,role_193_recovery,role_194_recovery}.json --dir overnight-wave19-role-witness
WAVE19_RECOVERY=1 python -m pytest -q overnight-wave19-role-witness/{test_frame,test_template,test_archive}.py
```

All native full receipts are locally hash-identified. Published excerpts are selected, not a compression or serialized checkpoint. No production source changes and no changes to `main` or neuromorphic branch.
