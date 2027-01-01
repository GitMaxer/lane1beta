# P94 reproduce

## Exact code and historical inputs

Use a local checkout at public donor commit 1a1db78e98142d915279aacd3f0b9da5431ddff9 (original Frontier03.3.9 historical source; Wave12 copied exact files to common 68afe63bb39dbf103883fd277a3244ce8cdf4de4). No merge or runtime edits. Python 3.12, NumPy2.3.5, CPU torch2.6.0+cpu for P94 new owner, plus PyYAML/regex/pyarrow/psutil as donor requirements. Historical raw owners ran torch2.8.0+cpu. The new run is not an exact reproduction of historical initialized owners.

Original source modules are independently verified by the 69 SHA-256/Git blob pins in DONOR_PINS.json. The runtime digest computed through native runtime_source_sha256 on actual imported runtime equals 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71. External official GPT2 BPE assets with both pinned SHA256 in donor owner.fresh under ASSETS/data/gpt2. Artifacts and synthetic prompt/numeric receipts are original public project research material.

    export REPO=/path/to/exact_donor_checkout
    export EXP="$REPO/experiments/knowledge_core_unification"
    export P94=/path/to/this_experiment
    python "$P94/verify_donor.py" "$REPO"
    export PYTHONPATH="$P94:$EXP/event_phase_binding:$EXP/phase_release:$EXP/ordered_recall:$EXP/continuation_geometry:$EXP/relation_fact_proposal:$EXP/relation_panel:$EXP/pole_writer:$EXP/pole_witness:$EXP/native_pilot:$EXP/vendored_frontier:$REPO/tests:$REPO"
    export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 MALLOC_ARENA_MAX=2 CUDA_VISIBLE_DEVICES=
    python -c 'from ziwago.organism.trainer_handoff import runtime_source_sha256; assert runtime_source_sha256()=="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"'
    python -m unittest discover -s "$P94" -p 'test_*.py' -v

Historical public ZIPs from original Actions run 52752349482, artifact names contrast-4801 and contrast-4813:

    gh run download 52752349482 --name contrast-4801 --dir "$LOGDIR"
    gh run download 52752349482 --name contrast-4813 --dir "$LOGDIR"
    python "$P94/audit94.py" --archive "$LOGDIR" --out historical_replay.json
    gzip -dc "$P94/historical_audit.json.gz" | cmp historical_replay.json -

ZIP SHA pins and exact member log SHA pins in HISTORICAL_RESULTS. The auditor rejects any changed log even if the historical algorithm would accept its contents. Actual full-vocab score bytes and W are not present in the historical log and cannot be reconstructed by this replay.

## New actual learned-duration controls

P94 source is a local disposable wrapper over exact donor owner.fresh, launch.run and experiment339.Session. Only custom EventBinding class and Session.begin after actual event record are installed with scoped hooks; no native runtime is edited. Six fixed serial mode/teacher arms (contrast0, contrast1, relative0, relative1, sham0, sham1) are independently initialized fresh interpreters. Same pinned seed6203 and exact initial export/axis hashes required. Use appropriate CPU affinity and bounded temporary capacity; no timing speedup claim.

    mkdir -p "$LOGDIR"
    python "$P94/run_native94.py" --assets "$ASSETS" --mode contrast --flip 0 > "$LOGDIR/new-contrast-0.log"
    I=$(python -c 'import json,sys; print(next(r["initial"] for r in (json.loads(l[6:]) for l in open(sys.argv[1]) if l.startswith("EP339 ")) if r["stage"]=="start"))' "$LOGDIR/new-contrast-0.log")
    test "$I" = 3a04b9657a850197ade7bf224b5a8cbc859c42dc19c82a918aec6fd6df423229
    for arm in contrast:1 relative:0 relative:1 sham:0 sham:1; do
      mode=${arm%:*}; flip=${arm#*:}
      python "$P94/run_native94.py" --assets "$ASSETS" --mode "$mode" --flip "$flip" --expected-initial "$I" > "$LOGDIR/new-$mode-$flip.log" || exit 1
    done
    python "$P94/audit94.py" --archive "$LOGDIR" --new --out new_replay.json

Use new compressed raw logs in this packet for replay of the actual completed experimental receipts, instead of training, if desired. Decompress each into its original filename in LOGDIR before the audit. Compare replay of those exact recorded logs (not wall-time-dependent fresh regeneration) with the published compressed audit. Verify SHA256SUMS. A failed initialization, source, measurement or native event gate is a result, not license to tune or substitute a new seed.
