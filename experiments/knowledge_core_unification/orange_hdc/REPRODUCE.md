# Orange HDC/VSA reproduction

This research directory belongs to `multidimensional-orange`; default native runtime unchanged. Use Python/NumPy/PyTorch dependencies of the repository plus the exact shared source pins in `../orange_context/shared_pins.py` and its `prepare_shared_sources.sh`. Native source probes require GPT-2 BPE vocabulary/merges explicitly supplied by user/project environment, no downloaded answer data. Most HDC tests do not need shared source files, whereas native source-bound transform math tests import the pinned shared bridge.

From repository root, set `HDC=experiments/knowledge_core_unification/orange_hdc`. Configure `PYTHONPATH` to include repo root, HDC and existing `orange_context`/shared pinned sources as in its run scripts. Use `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` for the CPU timing protocol. Compile optional CPU research kernels locally (do not commit binary):

```sh
export ORANGE_Q4_BINARY=/tmp/lane-hdc-q4.so
export ORANGE_SBC_BINARY=/tmp/lane-hdc-sbc.so
g++ -O3 -march=native -shared -fPIC -std=c++17 "$HDC/packed_q4_native.cpp" -o "$ORANGE_Q4_BINARY"
g++ -O3 -march=native -shared -fPIC -std=c++17 "$HDC/incremental_sbc.cpp" -o "$ORANGE_SBC_BINARY"
python -m unittest discover -s "$HDC" -p 'test_*.py' -v
```

Each `HDCxx_PREREG.md` records seed and controls; `HDCxx_RESULTS.json` raw evidence; reports clearly distinguish actual native stored synthetic addresses, archived physical event features, and real training/generation. Re-run each `benchmark_*.py` with output filename (and explicit args where needed), e.g. `python "$HDC/benchmark_native_q4.py" result.json "$ORANGE_Q4_BINARY"`. For native probes run `--help`; `native_map_probe.py` freezes original HDC06, `native_involution_probe.py` stronger HDC12 control. `run_native_queue.py` waits for complete first report, then executes preregistered independent seeds sequentially, refusing existing incomplete artifacts; requires explicit deadline and control file. Never run two heavy native probes in one owner or change a script while its corresponding experiment is active. Results are scientific candidates, not evidence for automatic main integration.

Optional HDC21 active cache: `export ORANGE_ACTIVE_SBC_BINARY=/tmp/lane-hdc-sbc-active.so; g++ -O3 -march=native -shared -fPIC -std=c++17 "$HDC/active_sbc.cpp" -o "$ORANGE_ACTIVE_SBC_BINARY"`. To verify completed native HDC06/HDC12 evidence, `python "$HDC/verify_native_map.py" source.json checked.json`; HDC22 `native_identity_fork.py` requires exact owner/fact-sidecar capture and optional same-seed original reference. `run_identity_queue.py` waits for native queue completion and runs independent HDC22 probes sequentially under its own deadline admission, never overwriting partial reports.

Prospective HDC24–27: `native_identity_guard_fork.py` reuses current actual training-source witness projection and exact same-owner fork; `native_phase_probe.py` scoped mixed-length fixture; `native_epistemic_fork.py` explicit negative source wrappers and spiking-only unknown training; `native_dht_live_probe.py` actual hippocampal stores and original native recall shadow. The optional sequential `run_adaptive_native_queue.py` waits for HDC22 and decides retention guard from independent full A/B gate, then runs phase and epistemic probes. `run_dht_queue.py` waits for that queue and runs genuine physiological DHT audits if time remains. All report statuses must be checked before interpreting results; never overwrite a failed/in-progress artifact, use a separately labeled rerun with documented reason.

HDC29/HDC30 require exact Wave5 donor files from `222ecf8da2bfefef2aa0f13bc231c1d1cec9347c`: `experiments/knowledge_core_unification/blue_hmce_identity/{identity_binding.py,vendor_hmce_typed_atlas.py}`, `blue_hmce_engineering/typed_geometry.py`, and `blue_phase_credit/phase_error.py`, export into a separate directory on `PYTHONPATH` (do not mix with older similarly named helpers). Implementations check donor SHA256, not branch names. HDC29 benchmark uses actual donor explicit source registry on controlled source data. HDC30 native peer-phase fork is prospective and conditional, not a result.

HDC33: additionally export exact peer `blue_hmce_native/{run_native,native_adapter,identity_native_adapter,identity_source_panel,source_panel}.py` from Wave5 `222ecf8da2bfefef2aa0f13bc231c1d1cec9347c` to a separate directory; prepend it and `experiments/knowledge_core_unification/next_native` to PYTHONPATH **only for HDC33** to avoid colliding helper names. Set `ORANGE_WAVE5_BLUE` to that directory for the adaptive queue. `python "$HDC/run_tagged_native_map.py" --repo "$PWD" --assets "$ORANGE_BPE_ASSETS" --seed 9153 --mechanical --out /tmp/hdc33.jsonl` starts one disposable actual native owner. Only run when no other native job is active. The new prep tests use this same peer path; mechanical and full native acquisition remain pending.

HDC34: `python "$HDC/benchmark_osc_recognition.py" /tmp/hdc34.json` runs independent synthetic OSC versus MAP repeated-filler and ordered-path stress. HDC34 is negative evidence; reference MAP item codebook was float64 (trace float32), explicitly accounted.

HDC35–39: synthetic benches `benchmark_rotated_osc.py`, `benchmark_factorized_bipolar.py`, `benchmark_factorized_collision.py`, `benchmark_banked_bipolar.py`; each takes an output JSON path. HDC37 additionally compile `g++ -std=c++17 -O3 -fPIC -shared "$HDC/factorized_lut.cpp" -o /tmp/orange-hdc-factorized-lut.so`; export `ORANGE_FB_BINARY=/tmp/orange-hdc-factorized-lut.so`; run `benchmark_factorized_lut.py`. This is a research-only exact CPU scorer; no runtime installation. Use one CPU thread as specified above. No energy measurement.

HDC40: `benchmark_progressive_bank_read.py` uses compiled HDC37 LUT for four-bank proof-verified cascade. HDC41: `benchmark_conformal_hdc.py` requires both completed HDC06 native JSON files and their independent VERIFIED SHA reports, then runs synthetic shift and archived-feature calibration. Sources only; no native output/weight edits.

HDC42 `benchmark_native_tensor_dht_shadow.py`: actual native SBC owner with synthetic addresses, negative candidate result; HDC43 `audit_native_feature_drift.py`: reads HDC06 verified files only. HDC44 `benchmark_compact_tdr.py`, HDC45 `benchmark_fast_compact_tdr.py`, HDC46 `benchmark_compact_projector_init.py` require exact `ORANGE_BPE_ASSETS` and one CPU thread; actual encoder/index/free initializer only, no native owner speech or checkpoint change. HDC47 `benchmark_stratified_dht_retention.py`: disposable native SBC object with synthetic observations. Each script takes a JSON output path; never replace actual runtime defaults.

HDC48 qualification/flood `benchmark_qualified_dht_retention.py`; HDC49 `benchmark_native_init_bundle.py` actual MoE+Coincidence SLL initialization proof, exact BPE assets (no physical ticks). HDC50 requires exact Wave6 `source_margin_credit/interval_credit.py` exported to separate path as `ORANGE_WAVE6_CREDIT` for adaptive queue. SHA pinned, full-vocab preflight `test_peer_slab_credit.py` uses synthetic W only; run `native_peer_slab_fork.py` only sequential with real current HDC22 reference. No default.

HDC51 `benchmark_hmce_retention_qualification.py`, HDC52 `benchmark_revision_retention_planner.py` require exact Wave5 HMCE donor path and actual disposable native SBC DHT. Their source groups/codes are fixture inputs, not authenticated production sources. HDC53 `benchmark_tdr_compile_archive.py` requires exact BPE assets; writes only temporary research compile archive, no learned W.

HDC54 `native_init_flat_parity.py` requires exact BPE assets and frozen shared source pins. Actual disposable Flat two-arm sequence only when no other native job active. No native default; full SHA and physical receipts required. HDC53 `test_tdr_compile_archive.py` post-run hardening uses bounded reads and directory fsync.

## Terminal signed ONSET and epistemic native evidence

Actual HDC205 seed9081 and HDC26 seed9111 are complete with exact common/outer owner restore. Independent verification checks original BPE assets, actual source receipts, strict EOS, teacher schedule, all archived feature and full-vocabulary score receipts, and refuses foreign/partial input. Neither command starts a new physical organism.

```sh
HDC=experiments/knowledge_core_unification/orange_hdc
ASSETS="$ORANGE_BPE_ASSETS"  # exact flat vocab.json + merges.txt, manifest SHA in HDC205_SOURCE_9081.json
OUT=$(mktemp -d)
python "$HDC/verify_native_signed_onset_fork.py" \
  "$HDC/HDC205_NATIVE_9081.json" "$HDC/HDC22_NATIVE_9081.json" \
  "$OUT/signed_verified.json" --assets "$ASSETS"
python "$HDC/verify_native_epistemic_fork.py" \
  "$HDC/HDC26_NATIVE_9111.json" "$OUT/epistemic_verified.json" --assets "$ASSETS"
# Independently regenerate exact seed9081 initial source archive (no trained owner).
python "$HDC/compile_native_source_archive.py" 9081 "$ASSETS" \
  "$OUT/initial9081.tdr" "$OUT/initial9081.json"
python - "$HDC/HDC205_SOURCE_9081.json" "$OUT/initial9081.json" <<'PY'
import json,sys
a,b=[json.load(open(p))for p in sys.argv[1:]]
assert all(a[k]==b[k]for k in ('seed','source_sha','archive_sha','archive_bytes','assets','token_count'))
PY
python "$HDC/audit_signed_credit_replay.py" \
  "$HDC/HDC205_NATIVE_9081.json" "$HDC/HDC22_NATIVE_9081.json" \
  "$OUT/initial9081.tdr" "$HDC/HDC205_SOURCE_9081.json" "$ASSETS" \
  "$OUT/signed_credit_replay.json"
```

HDC220 independently reproduces all 137 original scored teacher updates and 267 available archived actual query scores; it has no independent final native W SHA, no physical replay and no new free generation. For fresh prospective raw-square/absolute-linear/signed-linear discrimination, HDC221 component is verified by `python -m unittest test_native_onset_kernel_contrast -v` with exact assets and the pinned fixture paths. HDC221 full three-arm native behavior remains untested. HDC33 original recorded mechanical failure occurred before native owner admission (flat vs nested BPE layout); fixed wrapper adapter tests `python -m unittest test_peer_asset_root -v` pass exact asset SHA, malformed-layout refusal and cleanup. Rerun actual peer mechanical only under a new admitted experiment, not over the stored FAIL artifact.

See [full-history exact projector package](FULL_HISTORY_PROJECTOR_REVIEW_CARD.md) for clean archive generation with repository-relative imports, isolated RSS, and independent source BPE pins. Additional archive formats explicitly differ in retained history.

The adaptive queue now bounds future admitted children by the explicit deadline and marks a cutoff partial result instead of treating it as complete. This correction was made after the current queue started and does not retroactively control the existing process. Unit tests `python -m unittest test_native_deadline_child -v` pass completed/no-admission and actual isolated deadline interruption.
