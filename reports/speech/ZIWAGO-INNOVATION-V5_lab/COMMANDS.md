# V5 reproduction commands

Run from `C:\Users\yarma\Desktop\Ziwago18`. All analyses below use the existing isolated Python 3.14.6 environment and `tools/limited_run.py`; no model is constructed.

```powershell
$py = "reports/speech/.venvs/speech013r_py314/Scripts/python.exe"
$lab = "reports/speech/ZIWAGO-INNOVATION-V5_lab"
$v4 = "reports/speech/ZIWAGO-INNOVATION-V4_lab"
$v2 = "reports/speech/ZIWAGO-INNOVATION-V2_lab"
$out = "$lab/output"
$env:OPENBLAS_NUM_THREADS = "1"

# Supplied V5 unit suite (recorded result: 6/6 PASS, 0.57 GB peak)
Push-Location "$lab/Ziwago_V5"
python ../../../../tools/limited_run.py --ram-pct 35 --cpu-pct 30 --log ../output/v5_tests_limited.log -- $py -B -m unittest -v
Pop-Location

# Supplied screen and fixed-W audit over V2 TRAIN captures 002/004/006/008
python tools/limited_run.py --ram-pct 55 --cpu-pct 50 --log "$out/v5_analysis_limited_final.log" -- $py "$lab/run_v5_analysis.py" $v4 $v2 $out "$v2/output/jobs/002" "$v2/output/jobs/004" "$v2/output/jobs/006" "$v2/output/jobs/008"

# V5 deep TRAIN-only probes and grouped span readout; 7,776 exact within-family permutations
python tools/limited_run.py --ram-pct 55 --cpu-pct 50 --log "$out/deep_analysis_success.log" -- $py "$lab/deep_v5_analysis.py" $v4 $v2 $out "$v2/output/jobs"

# Pure archive-only excitability operator math; 96 saved zone traces
python tools/limited_run.py --ram-pct 35 --cpu-pct 30 --log "$out/operator_math_success.log" -- $py "$lab/operator_math_check.py" "$v2/output/jobs" "$out/operator_math_check.json"
```

The recorded final deep run exits with code 0 and reports `PARTIAL_CV_BASELINE`: all 144 rows with an archived full-CV baseline match; seed 20264003 has insufficient support for one of three folds, so its 32 supported-family rows are reported without claiming baseline parity. Earlier exploratory runner errors are preserved locally and summarized in the run log history; they are not model-job failures.

## Integrity references

- Input archive: `Ziwago_V5.zip`; exact SHA-256 is in [manifest.json](manifest.json).
- External directive: `Ziwago_V5_Directive.md`; exact SHA-256 is in [manifest.json](manifest.json).
- Four selected capture file hashes and V4 evidence archive hash: [input_manifest.json](output/input_manifest.json).
- Original package SHA pins and pinned neuron source hashes: [source_hashes.json](output/source_hashes.json).
- **No production, full-organism, checkpoint, training, or free-generation command was run in V5.**
