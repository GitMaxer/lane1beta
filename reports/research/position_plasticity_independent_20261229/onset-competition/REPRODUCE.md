# Reproduce
Use the existing pinned independent protocol and CPU environment described in ../pilot-complete/REPRODUCE.md. No new dependencies. Place onset_competition.py alongside independent_run.py and timing_control.py in independent_protocol/. Existing raw stock pilot receipts must be reproduced locally; archived compact scalars are insufficient for exact W diagonal replay. The code checks the full previous native base receipt, pre/post state dictionaries including W hashes, source owner and vocabulary, first-position role receipt hashes, and the two native full vocabulary diagonal dot products for each eligible row. Runtime pin and source hash appear in output. New literal probes have actual native simulation ticks and state rollback. Raw role reads are taken from the archived physical receipt rather than simulated again.

```bash
source independent_protocol/env.sh
mkdir -p onset_competition
for seed in 302 304; do
  python -u independent_protocol/onset_competition.py --assets /path/to/assets --raw raw --out onset_competition --seed "$seed"
done
python onset_competition/archived_contrast.py --raw raw --out onset_competition/archived_contrast.json
python onset_competition/verify.py onset_competition/onset_302.json onset_competition/onset_304.json --out onset_competition/pairs.json
python onset_competition/compact.py onset_competition/onset_302.json onset_competition/onset_304.json --out onset_competition
(cd onset_competition && python -m unittest -v test_verify.py)
```

Standalone numerical audit of published compact receipts: replace the inputs to verify.py with onset_302_compact.json and onset_304_compact.json; no runtime installation needed. Only the full native rerun verifies state and full digest, the compact verifier checks scalar closure, pairing and diagonal winners, not recomputation of withheld W or population arrays. Seeds 302 and 304 were pre-exposed; never present this as independent GPU qualification.
