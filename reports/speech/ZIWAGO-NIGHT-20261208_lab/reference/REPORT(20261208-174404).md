# SPEECH-017 evidence report

## Execution status

- Overall: **RUNTIME_EXPERIMENT_COMPLETE / QUALITY_PARTIAL / REPLICATED_ACQUISITION_NOT_DEMONSTRATED**
- Preflight: **PASS**; protected command: **PASS**
- Model job: **COMPLETED**, return code `0`, slots consumed **1 / 1**
- Runtime plan SHA-256: `d5fc491058eba39f8e4d82ba2290170377c96b04659695402dfc29751a983b59`
- Production files changed: **No**; final production source hashes match their pinned values.
- Checkpoint loaded: **No**; Normalization VJP: **OFF**; SPEECH-018: **not started**.

## Preflight and resources

- Tests: **113 passed** (90 inherited + 23 SPEECH-017). Torch-free.
- Paired mock: **PASS**; seeds `[20262700, 20262701]`, train/heldout/reserved `32/32/64`, `16` minibatches × `8`, `512` capture calls; reset/atomic/stale-status controls passed: `True`.
- Preflight cap: `2113334476` bytes; live launch cap: `2231499161` bytes; minimum `2,000,000,000`.
- Python: `C:\Users\yarma\Desktop\Ziwago18\reports\speech\.venvs\speech013r_py314\Scripts\python.exe`; CPU-only, one thread, watchdog 120 s.
- Earlier BLOCKED_RESOURCE and harness diagnostic logs remain in the evidence archive.

## Independent rescore

- Rescore status: **PASS**
- Runtime audit: **PASS**; 64/64 accepted batches and 18/18 checkpoints.
- Native credit captures validated independently: **512**
- Margin scalar ranges: `{"native": {"n": 256, "min": 1.0, "max": 1.0, "mean": 1.0}, "margin": {"n": 256, "min": 0.018526432491047833, "max": 1.654760510309691, "mean": 0.6338355556991254}}`
- Candidate advantage screen: **False**; replicated acquisition: **False**.

### Seed 20262700

- Frozen held-out NLL / correct: 0.6840410562614461 / 18
- Frozen reserve NLL / correct: 0.6780164760936482 / 42
- native: held-out NLL/correct `0.680897` / `19`, ΔNLL gain vs frozen `0.003144312270528138`, gained/lost correct IDs `3/2`, quality `False`, acquisition `NOT_DEMONSTRATED`.
  - Reserve NLL/correct `0.672387` / `42`, retention `FAIL`, lost baseline-correct IDs `4`, reset `PASS`; held-out reset `PASS`.
- margin: held-out NLL/correct `0.683040` / `19`, ΔNLL gain vs frozen `0.0010007295651672798`, gained/lost correct IDs `3/2`, quality `False`, acquisition `NOT_DEMONSTRATED`.
  - Reserve NLL/correct `0.676306` / `43`, retention `FAIL`, lost baseline-correct IDs `4`, reset `PASS`; held-out reset `PASS`.
  - Margin minus Native ordinary held-out ΔNLL: `0.002143582705360858` (positive means Margin NLL is worse).

### Seed 20262701

- Frozen held-out NLL / correct: 0.6325535972154802 / 20
- Frozen reserve NLL / correct: 0.6199489570760957 / 50
- native: held-out NLL/correct `0.585538` / `32`, ΔNLL gain vs frozen `0.0470152800155329`, gained/lost correct IDs `12/0`, quality `True`, acquisition `PASS`.
  - Reserve NLL/correct `0.582156` / `64`, retention `PASS`, lost baseline-correct IDs `0`, reset `PASS`; held-out reset `PASS`.
- margin: held-out NLL/correct `0.586619` / `32`, ΔNLL gain vs frozen `0.04593483585981173`, gained/lost correct IDs `12/0`, quality `True`, acquisition `PASS`.
  - Reserve NLL/correct `0.586043` / `64`, retention `PASS`, lost baseline-correct IDs `0`, reset `PASS`; held-out reset `PASS`.
  - Margin minus Native ordinary held-out ΔNLL: `0.001080444155721172` (positive means Margin NLL is worse).

## Interpretation

This is a fixed synthetic two-class sequence task and a lab-only diagnostic of scalar modulation on actual SLL credit. It is not a production language-generation result. The margin branch uses validated raw `SLL.learn()` credit and applies the protocol scalar once; there is no extra division by four.

SPEECH-018 was not started.
