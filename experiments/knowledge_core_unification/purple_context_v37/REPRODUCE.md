Use P19 pinned native source, public BPE, P27 and P32 exact reference.
```sh
python run.py --repo "$REPO" --assets "$ASSETS" --out raw/2963_A144_recovery.json
python audit.py --candidate raw/2963_A144_recovery.json --prior ../purple_context_v32/raw/2963_context_dose_A144.json --out summary_reproduced.json
```
Only safe aggregates are distributed; exact owner checks require local replay.
