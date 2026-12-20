# Architect's S015R review
Input S015 evidence SHA-256: a56cdd5b2b5bd4c78b5b68e0362109a47bda271f8f4622b9469d5e6ede508fce.
CRC and all 159 manifest entries PASS; external report and audit match.
142 raw records, two native captures, zero training arm starts. S015 remains PARTIAL.
Independent NumPy reconstruction from raw JSONL and pinned E/T: maximum discrepancy
of expected vectors vs supplied audit <= 1.14e-13 (different NumPy/BLAS).
See S015_credit_regression.json for the supplied measured vectors and reference.
This is not a new model job.

Changes limited to the lab:
- mixed componentwise tolerance + preserved global relative gate and near-zero rule,
  explicit parity metrics including old strict verdict on both pass/fail.
- record expected credit; preserve actual captured credit, no rescaling/substitution.
- float32 rounding in mock native credit.
- require actual disposable weight immutability for recurrent-only control.
- enforce frozen parameter check before branch update.
- derive completion from accepted count, checkpoints, path and reset.
- update task manifest/ bootstrap pins, new evidence ZIP filename and actual ledger/terminal.
- five additional regression tests. Existing scientific schedule unchanged.

Checks here: Linux Python 3.13.5, NumPy 2.3.5;
isolated bootstrap --tests-only, 60/60 passed including full mock orchestration.
Production reference source bytes from earlier reviewed laboratory match the pinned SHA.
Static unresolved-name check passed for six changed/entry files; Python compilation passed.
No Torch import in bootstrap/test process; no live SLL/Mesh or Windows Job Object run.
The actual Windows launcher and actual runtime must be validated on the user's machine.
Previous tests.log is original S015 artifact, retained as pinned input, not a new test result.
S015 baseline seed 20262300 16/16; a two-seed acquisition claim is not possible if
this ceiling repeats. No seed replacement and no change to quality criteria.
No output ledger or previous model-job outputs shipped, no checkpoint or venv.
