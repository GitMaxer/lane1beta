# Reproduction (fresh isolated native CPU runner)
   
This runner depends on published research scripts rather than unshipped raw prior receipt archives. Download the pinned public native source archive and the earlier research archive, not main or any private artifact. Extract native archive into `source/`, extract `reports/research/overnight_four_directions_20261229/*` from commit `5c56509bb725125d0ea5b144d7e83fa86b8df3b1` into `prior/` (four path components stripped). Install CPU Torch 2.9.1+cpu and runtime dependencies into `deps/` using the official CPU wheel index and public package index, and official GPT2 assets into an isolated assets directory with `data/gpt2/vocab.json` and `data/gpt2/merges.txt`. Asset hashes match prior research. Python 3.12.16; NumPy 2.6.0; PyTorch 2.9.1+cpu; regex 2026.12.31; PyYAML 6.0.5; psutil 7.2.2. These runtime packages are not identical to project's Windows lockfile; explicit pinned source and environment are logged. Native source SHA should be checked. All local files are in the isolated workspace, no checkpoint or default production mutation.

Run from the root of that workspace:
```bash
source independent_protocol/env.sh
mkdir -p raw
python -m unittest independent_protocol/test_gate.py
python independent_protocol/independent_run.py --assets /path/to/assets --dir raw --seed 301 --mode stock
python independent_protocol/independent_run.py --assets /path/to/assets --dir raw --seed 301 --mode content_only
python independent_protocol/independent_run.py --assets /path/to/assets --dir raw --seed 301 --mode eos_only
python independent_protocol/independent_run.py --assets /path/to/assets --dir raw --seed 301 --mode freeze
python independent_protocol/independent_run.py --assets /path/to/assets --dir raw --seed 301 --mode count_matched
python independent_protocol/independent_run.py --assets /path/to/assets --dir raw --seed 301 --mode norm_matched
python independent_protocol/summarize.py --raw raw --out independent_protocol
```

Matched controls require actual completed stock and content-only training receipts for the same seed. Repeat for 302,303,304 according to preregistration. Before comparing outcomes, assert same starting live-state fingerprints between arms. Failed seed/arm attempts stay visible; an unqualified base is not filtered out.

The native entry point is `ZiwagoOrganism.train_wave_with_neuromodulator_reward` plus actual rollback-constrained native inference; the prior Wave20 protected W-credit and Wave21 role-lane observational harness are common controls. The only inter-arm writer intervention is the mesh-vector encoder direction directly before the native in-place write. Writable monkeypatches are transactional and restored; no source files edited.
