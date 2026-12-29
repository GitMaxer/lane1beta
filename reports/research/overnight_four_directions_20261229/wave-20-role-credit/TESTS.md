# Native and research verification

- **50 passed** final focused native suite (`test_v19_spiking_language.py`, `test_nightlab_10_credit_frame_owner.py`, `test_v26_training_credit_contracts.py`, `test_local_credit.py`, `-k 'not V19TokenizerTests'`), includes 11 reported subtests, not added to pass count. Nine tokenizer tests deselected because the pinned checkout has no root `data/gpt2` assets (reproducible external public GPT2 assets are provided to the real runtime in this experiment). Initial broader suite had one unrelated CLI subprocess environment failure (Python `-I` ignores PYTHONPATH, torch not installed globally), nine missing-asset setup errors, 46 passes. These are environment limitations, not evidence of a native code change or a passed full suite.
- **22 passed** actual native archive / bounded projection tests in `test_actual.py`; 4 small geometry checks, 18 actual archive tests across six completed runs. Exact before panel full logits and physical source checkpoint, native zero hippocampal writes, actual local update receipts, bounded projection, old lexical outputs, negative memory and complete physical output status. Total 72 focused final passes, nine deselected separately.
- Actual training input source and all accepted Wave19 writer receipts reproduce exactly. Initial observer failed when inactive `hippocampus` field was absent in spiking-only module scope. Fixed schema assertion, verifying zero store attempts plus same live native fingerprint namespace. Six full reruns, no initial unarchived execution counted.

CPU one-thread OMP/MKL/OpenBLAS. Public GPT2 assets and pinned source identified in Wave19. From workspace root, with the exact prior research inputs available (adapt paths if needed):

```bash
source overnight-wave20-role-credit/env.sh
for seed in 193 194; do
  for arm in native frequency protected; do
    python overnight-wave20-role-credit/role_credit.py --assets lane-web-r2-assets --dir overnight-wave20-role-credit --prior overnight-wave17-response-span --role-prior overnight-wave19-role-witness --seed "$seed" --arm "$arm"
  done
done
python overnight-wave20-role-credit/summarize.py overnight-wave20-role-credit
python -m pytest -q overnight-wave20-role-credit/test_actual.py
```

Full archived receipts SHA256 listed separately; selected raw transparent trace excerpts only, all 6 actual executions complete. No GPU or native production files changed.
