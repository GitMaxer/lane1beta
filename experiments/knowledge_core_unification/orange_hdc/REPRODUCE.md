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
