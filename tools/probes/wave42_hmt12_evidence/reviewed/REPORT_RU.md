# Wave42 — независимая проверка текущего HMT12 (255 Python-файлов)

**Статус:** detached candidate, не автоматический допуск и не замена прежней CRITICALITY-source записи. Исходные закрытые guards/historical test files не изменены. Это отдельный набор воспроизводимых доказательств до решения об admission.

## Источники и пределы

- Историческая точка: `e21f0cb24a883749340c5f1c8e00e31f7bf3786c`; 233 `.py`; exact typed package digest `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`.
- Текущий исследовательский кандидат: исходная HMT12 source review `cfd6032f285e078c10294cb482e76b0ecdb2b6da`, идентичный 255-file runtime в Orange `4d8294b73dac9c72669dd1d7ceb29b95497c17ad` (проверены точные байты). Digest `c552b51f72cddeea9dc138a78330bb80e9d08592b31a163bc1280a269c83d743`; Git tree `cadfc16ff6c8ab05f25287ca7455eddc26a9dc3e`, на момент аудита также Yellow/Purple. 22 новых harmonic-модуля; изменения только `core/sdr.py`, `organism/integrated.py` относительно historical. Existing candidate generator проверяет exact inventory + AST старого default пути после исключения только нового opt-in метода/параметра; unchanged guard pins one actual MoE source digest `e9be382b084c3362a0b91b920e80ef766a634adf9f653e3f12063db665a2c7d9`.
- `HMT12_SOURCE_REVIEW.json` (exact existing manifest SHA256 `3d506e4cfc5926c9713fe601d4664ca67351861d6f439c7e0e2f6a0954f17e91`) содержит 24 source deltas, 148 consumer, 31 mesh и 7 helper file pins. All 186 exact input bytes checked (136 local exact, 50 fetched and hash-checked). `CANDIDATE_MANIFEST.json` lists actual generated output pins. `TEST_INPUT_PINS.json` lists historical test/fixture and disposable namespace-adjusted test file SHA256. No hidden private state.
- Python 3.12.16 / PyTorch 2.16.0 CPU, single-thread (`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`). Public GPT2 vocab and merges SHA256 checked by original audit. No GPU or training/generalization performance claim; six panels use fresh untrained owner with restricted candidate vocabulary as original audit.

## Фактически выполнено

1. Existing exact `reproduce_hmt12_review`: all five source-qualified consumer suites **32/32 each historical/current**, both factorized dynamics/settlement audits exit0. Dynamics: 18 endpoint parity runs, 768 frame parity ticks per line. All discrete/non-timing fields exact.
2. Six original physical Wave42 test modules copied from exact historical source and compared to current checked-in bytes. Only import/mock namespace adjusted in local candidate; original checked-in test files and admission records untouched. Actual pytest **39/39 PASS**. This does not pretend the old 21 source qualification tests apply unchanged to a different source record.
3. Original `audit_recorded_projection --assets`: 6/6 public panels, 48 actual ticks per line, all internal native frames/owners exact, 6/6 restored anchor. Non-timing JSON leaf equality.
4. Original `audit_compiled_recorded_projection --assets`: 3 synthetic +6 public panels per line, all raw fields/frames/owners exact, non-timing JSON equality.
5. Original `delayed_credit`: 27 seed/delay/pulse/sign panels per line, entire JSON byte-identical.
6. Original `matched_delayed_learning --adaptive-panel`: 3 seeds ×4 regimes =12 panels /576 actual visit receipts per line, zero zero-matched visits, non-timing exact. Only explicit timing fields differ (`train_ns`, `cumulative_train_ns`, `probe_ns`, `elapsed_ns`); no semantic data excluded. `matched_metaplasticity.py` has no standalone executable __main__; exercised via adaptive-panel path and focused tests, no separate standalone physical result claimed.
7. New direct `physical_receipts.py` independently repeats historical public six-panel input/output (same exact GPT2 assets) with capture of ordered actual Mesh frame, actual input, exact owner endpoint for each tick; sensory windows also capture actual ZoneEventFrame and per-present output, before/after full export SHA + all top and core leaf hashes. Complete 6/6 panels /48/48 actual ticks per line. Whole JSON receipts byte-identical (SHA256 `424aacd82d149a5713a03815dddbe1ade2bccf54ce4ee6728b64e626415ee24f`), with separately excluded only wall-clock `latency_ms` from generated response dict; no output, owner or frame exceptions. This is measured parity of default path, not semantics advantage or activation of new harmonic mechanism.

## Воспроизведение

Use the already checked-in `experiments/knowledge_core_unification/purple_hmt_native_qualification_p367/{hmt12_source_candidate,reproduce_hmt12_review}.py` from exact reviewed consumer source, historical native package under `$HIST`, exact 255 runtime and all pinned consumer files under `$REVIEW`. Explicitly require original historical generator and new candidate generator, never point old guard at changed runtime or edit its constants.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$REVIEW"
python -m experiments.knowledge_core_unification.purple_hmt_native_qualification_p367.reproduce_hmt12_review --historical "$HIST" --current "$REVIEW" --out /tmp/HMT12_REPRO_RESULTS.json
python -m experiments.knowledge_core_unification.purple_hmt_native_qualification_p367.hmt12_source_candidate --historical "$HIST" --current "$REVIEW" --consumers "$REVIEW" --dest "$CAND"
# In a separate fresh historical checkout, exact existing historical guard:
cd "$HIST"
python -m tools.probes.prepare_wave42_criticality_source_qualification --record wave42-criticality-b0481df
# Run commands in $HIST with NS=zano_research_criticality_b0481df
# and $CAND with NS=zano_research_hmt12_candidate. Public assets root contains data/gpt2/{vocab.json,merges.txt}.
python -m tools.probes.$NS.audit_factorized_dynamics
python -m tools.probes.$NS.audit_factorized_settlement
python -m tools.probes.$NS.audit_recorded_projection --assets "$ASSETS"
python -m tools.probes.$NS.audit_compiled_recorded_projection --assets "$ASSETS"
python -m tools.probes.$NS.delayed_credit
python -m tools.probes.$NS.matched_delayed_learning --adaptive-panel
# Independently capture ordered public current and historical frames in their respective source roots:
PYTHONPATH="$PWD" python /path/to/evidence/physical_receipts.py --namespace "$NS" --assets "$ASSETS" --out /tmp/$NS-public.json
```

For physical focused tests in isolated `$CAND`, copy six historical `tests/test_zano_{compiled_recorded_projection,delayed_credit,factorized_dynamics,matched_delayed_learning,matched_metaplasticity,recorded_projection}.py`, checking `TEST_INPUT_PINS.json`. Replace only `zano_research_criticality_b0481df` with `zano_research_hmt12_candidate` in those disposable copies. Copy unchanged `tests/nightlab_native_fixtures.py`, `tests/test_v19_spiking_language.py`, exact two historical root training entrypoints and corresponding `training/{__init__,_compat,legacy/*}` files listed in `TEST_INPUT_PINS.json`. Then `PYTHONPATH="$PWD:$PWD/tests" python -m pytest -q tests/test_zano_*.py` in candidate. Historical original tests remain unchanged and are evaluated by original CI.

`verify_receipts.py` verifies manifest inventory, all six explicit non-timing comparisons, exact public receipt equality and recorded counts using only Python stdlib. Full raw receipts losslessly archived with xz; no private checkpoints/token data. Commands log records four extra direct audit executions with start/complete UTC; factorized audits are performed by existing reproduce script. `SHA256SUMS` pins complete evidence package excluding itself. Separate independent review is required before sealing a new source qualification record. Do not repin old records, skip guards, or assert scientific production qualification from this package alone.
