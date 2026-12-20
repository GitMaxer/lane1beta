# SPEECH-002 — loader/resource map

Checkpoint: `Produce\checkpoints\ziwago_v20_candidate_1794861398273957700.pt` (1,954,794,600 bytes), pinned SHA-256 `880acb705fdfaeb437a2f370df445c96c28f8f8576dcbcde4f934bd0bf26dd8b`. No full restore was attempted.

## Observed resource gate

- Safe Job Object caps seen in this task: 2.71 GB (metadata probe), 2.71 GB and 2.77 GB (final tiny seeds), from `limited_run.py --ram-pct 55 --ram-free-pct 45 --cpu-pct 40`.
- The repository handoff records a fresh full-organism construction peak of 3.97 GB in `docs/V2_HANDOFF.md` §22 and `ba44_current_snn_probe_final_20261119.log`. Current safe caps were below that constructor-only measurement. Restore peak is unknown. A full model process was therefore not started.
- Current drive has about 49.5 GB free. Scratch disk is not the observed blocker; RAM Job cap is.
- Do not apply a fixed 10 GB rule: resource gate is the measured constructor peak against the current dynamic limiter cap, then add measured restore/rollback headroom in a later authorized run.

## Current high-level restore path

| Stage | Code location | Allocation / semantics |
|---|---|---|
| Construct owner | [`organism_core.py:178`](../../../ziwago/organism_core.py#L178), core creation around line 196 | `ZiwagoOrganism.__init__` creates the full `ZiwagoPureSynapticDialogueOrganismV14` and its modules before `auto_load_checkpoint` dispatch; that constructor had prior measured peak 3.97 GB. |
| Safe envelope load | [`organism_core.py:864`](../../../ziwago/organism_core.py#L864), [`organism_core.py:1495`](../../../ziwago/organism_core.py#L1495) | Expected SHA path copies the file into `runs/.checkpoint_snapshots`, hashes it, then maps the verified snapshot with `weights_only=True, mmap=True` inside `_readonly_checkpoint_mapping`. V20 validates envelope and passes the preloaded payload to core restore. This code was inspected, not executed here. |
| Runtime rollback | [`flat.py:174`](../../../ziwago/organism/flat.py#L174), [`flat.py:218`](../../../ziwago/organism/flat.py#L218) | Before image reuses live tensors, records tensor versions, and streams version-tracked large tensor bytes to a temporary file. It may add disk traffic and bounded CPU buffers; its restore-time memory/RSS was not measured in this task. |
| Payload container copy | [`flat.py:110`](../../../ziwago/organism/flat.py#L110) | Deep-copies dict/list/tuple containers while preserving tensor objects/storage aliases, avoiding a second wholesale copy at this stage. |
| Remove duplicate aliases | [`flat.py:949`](../../../ziwago/organism/flat.py#L949) | Drops flat legacy fields when `core_runtime_state` is authoritative, before state application. Metadata probe found 2,247 storage groups referenced by aliases. |
| Apply state and migrations | [`flat.py:6530`](../../../ziwago/organism/flat.py#L6530), [`flat.py:6559`](../../../ziwago/organism/flat.py#L6559) | Strict schema/tokenizer validation, transactional runtime-state apply, restore migrations, then readout overlay/resizing. Direct no-preloaded core path uses eager `torch.load(..., weights_only=True)` because Windows read-only mmap cannot safely receive in-place restore writes. High-level v20 expected-hash route already uses a preloaded read-only map; do not substitute a different loader without parity evidence. |
| Evaluation rollback | [`flat.py:1604`](../../../ziwago/organism/flat.py#L1604) | Large runtime tensors are version tracked and disk backed; evaluation suppresses learning and restores dynamic state/RNG. Tiny rollback was measured true; full checkpoint evaluation rollback was not. |

## Metadata-only storage map

Repository probe `tools/probes/ckpt_layout.py` reads `data.pkl` with a custom Unpickler and replaces storage/tensor rebuilds with metadata stubs; it does not read tensor payload entries. It ran under a 2.71 GB cap against the checkpoint after SHA pin verification. Result: 9,871 tensor paths; 7,497 unique storage IDs; 2,247 shared-storage groups; 1.939 GB unique stored bytes. The data is a layout estimate, not peak resident memory.

Largest distinct examples (float32 storage sizes): `w_readout` 256×50,257, ~51.5 MB; `w_dend_out`, `w_core_dend_out`, `w_swr_dend_out` 8,192×512, ~16.8 MB each; `token_embed` 50,257×64, ~12.9 MB; `w_stimulus_to_onset` 64×50,257, ~12.9 MB; repeated 1,024×1,024 fields, ~4.2 MB each. Many paths point to the same storage. See [`checkpoint_layout.txt`](checkpoint_layout.txt) and [`checkpoint_layout_verified.log`](checkpoint_layout_verified.log).

## Next safe experiment

Do not retry full restore under a cap below the recorded 3.97 GB constructor-only peak. A later resource-gated task can first remeasure current headroom and constructor peak, then permit one bounded restore only if the computed Job cap exceeds constructor + measured restore + rollback headroom. It must keep strict schema, expected SHA, `weights_only`, current transaction and standard V20 path; log constructor, snapshot staging, mapping, validation, restore, one-token smoke, RSS/commit/VRAM, temporary backup bytes, wall time and exact rollback parity. No mmap/half/meta/assign/transaction bypass is proposed.
