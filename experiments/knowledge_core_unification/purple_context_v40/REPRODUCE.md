Use P19 pinned public native source, public BPE, P27 and P39 exact
six-wave reference. No direct readout substitution.
```sh
python run.py --repo "$REPO" --assets "$ASSETS" --out raw/2963_dose_premesh.json
python qualification.py --candidate raw/2963_dose_premesh.json --prior ../purple_context_v39/raw/2963_dose_physiology.json --out summary_reproduced.json
python -m unittest -v test_qualification
```
Only aggregate telemetry published. Actual native receipts and arrays
are independently checked but remain with the disposable replay.
