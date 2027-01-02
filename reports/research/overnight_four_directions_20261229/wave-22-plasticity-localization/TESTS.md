# Verification

- **32 passed** native focused `test_sll_learning_scalar_admission.py`, `test_nightlab_10_credit_frame_owner.py`, `test_v26_training_credit_contracts.py`.
- **4 passed** explicit scope-selected `test_knowledge_pack_contract.py -k 'native_sll_batch_receives or sll_projector_freeze or warmup_switches or column_warmup'`, 16 intentionally deselected, no failures.
- **44 passed** final actual archive verification `WAVE22_SINGLE=1 python -m pytest -q overnight-wave22-plasticity-localization/test_archive.py`. Includes direct hash of local complete generated donor W, exact runtime/vocab/owner namespace, native learning receiver scope and applied update counts, 396 true same-host first-read/physical input/source proofs under full native W-only transplant, old lexical/negative source, and exact prior full-donor W and native output replay. Total **80 focused final passes**.
- Initial two narrow encoder scope archives had 2 failed matched receiver tests (copied globals bypassed the separate protected W credit hook while 23 local updates were scored). Fixed instrumentation dynamic dispatch and fully reran both, final receipts require 23 actual projected W updates per scope. The confounded initial raw outputs are excluded from all counts and conclusions. Local archived hashes listed separately, not uploaded opaque. No native production file changed.

Exact pinned native checkout and public GPT2 assets identified in Wave19. One-thread CPU. From workspace root, with preceding verified local research raw receipts available:

```bash
source overnight-wave22-plasticity-localization/env.sh
# Launch the two full donor arms and both-freeze arms concurrently for each seed.
for seed in 193 194; do
  for arm in off factor both_freeze; do
    python overnight-wave22-plasticity-localization/drift_run.py --assets lane-web-r2-assets --dir overnight-wave22-plasticity-localization --prior overnight-wave17-response-span --role-prior overnight-wave19-role-witness --lane-prior overnight-wave21-role-lane --seed "$seed" --arm "$arm" &
  done
done
wait
for arm in rep_freeze mesh_freeze projector_freeze temporal_freeze mesh_encoder_freeze; do
  python overnight-wave22-plasticity-localization/drift_run.py --assets lane-web-r2-assets --dir overnight-wave22-plasticity-localization --prior overnight-wave17-response-span --role-prior overnight-wave19-role-witness --lane-prior overnight-wave21-role-lane --seed 194 --arm "$arm" &
done
wait
python overnight-wave22-plasticity-localization/summarize.py overnight-wave22-plasticity-localization
WAVE22_SINGLE=1 python -m pytest -q overnight-wave22-plasticity-localization/test_archive.py
```

Full donors local `.pt` only; validated own W restored after each cross-donor panel. A matched local transplant is an experimental intervention, not an authorized production import. Main and native files unchanged. `summary_totals.json`, split per-seed summaries and cross-state summary plus selected excerpts are transparent, not serialized checkpoints.
