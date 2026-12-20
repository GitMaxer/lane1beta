# V3 Iteration 01 — RUN_RECORD

- Date: 2026-12-10.
- Project/output: `C:\Users\yarma\Desktop\Ziwago18\reports\speech\ZIWAGO-INNOVATION-V2_lab\output`.
- Environment: Python 3.14.6, NumPy 2.5.1; no Torch/model import in the V3.1 audit path.
- Commands: `python -B -m unittest -v` in V3.1 tools; `python -B night_audit.py <V2 output>`; `python -B export_subset.py <V2 output> night_subset.zip`; `python -B reproduce_first_wrong.py <V2 output> <result.json>`.
- Tests: V3.1 12/12 passed; V3 original audit 5/5 passed via explicit isolated discovery; V3 synthetic audit equals packaged expected result.
- Raw night audit: exit code 2, status INCOMPLETE, 10 result records, 6 TRAIN provenance rejects. Raw output preserved unchanged.
- Export: 64 original files, 18 job directories, 10 fit heads; byte-for-byte comparison passed; slots 213 and 241 excluded.
- Model jobs / learning / checkpoint: zero / not called / not loaded.
- Resources: no model process or limiter slot used; only JSON/NumPy offline analysis.
- Main finding: first free token is already wrong at the frozen affine readout on some fresh inputs; for audited pairs no first-observed teacher/free input divergence was found. Other prompts have no fresh event.
- Limit: archived RNG and hidden dynamic state are not certified; teacher capture logits are placeholders and are not treated as fitted-head outputs.
- Next step: same-TRAIN-frame masked pre-/post-pooling activity probe, family-held-out, frozen readout, no DEV selection.
