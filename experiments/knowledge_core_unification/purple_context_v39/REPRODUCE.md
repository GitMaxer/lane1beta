Use P19 pinned public native runtime, full public BPE, P27 and
exact P37 six-wave reference. No direct readout substitution.
```sh
python run.py --repo "$REPO" --assets "$ASSETS" --out raw/2963_dose_physiology.json
python qualification.py --candidate raw/2963_dose_physiology.json --prior ../purple_context_v37/raw/2963_A144_recovery.json --out summary_reproduced.json
python -m unittest -v test_qualification
```
Only aggregate telemetry published. Physical state arrays and native
owner, score and teacher receipts remain local to the replay.
