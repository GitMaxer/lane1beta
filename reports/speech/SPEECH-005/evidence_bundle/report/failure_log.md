# SPEECH-005 execution failures and resource accounting

**Count:** 9 `tools/limited_run.py` child launches; 4 completed and 5 failed. The SPEECH-005 hard ceiling was 8 launches. This cap was exceeded by one. This is a process error and is retained in the evidence record.

| Launch | Log | Outcome |
|---:|---|---|
| 1 | `limited_seed_20261206.log` | Torch DLL initialization failed at a 1.31 GB Job Object cap during import. |
| 2 | `limited_seed_20261206_retry.log` | PyTorch CPU allocation failed at 1.47 GB cap while constructing tiny core. |
| 3 | `limited_seed_20261206_final.log` | Harness defect: called missing `S2.state_hash`; corrected to existing `tree_hash`. |
| 4 | `limited_seed_20261206_replay.log` | Experiment reached output serialization; recursive conversion of runtime snapshots raised `MemoryError`. |
| 5 | `limited_seed_20261206_compact.log` | Experiment reached JSON write; materializing serialized output raised `MemoryError`. |
| 6 | `limited_seed_20261206_compact2.log` | Completed seed 20261206. This intermediate artifact was superseded by later successful reruns. |
| 7 | `limited_seed_20261206_cleananchor.log` | Completed seed 20261206. This intermediate artifact was superseded by the final seed artifact. |
| 8 | `limited_seed_20261206_repro.log` | Completed and retained as `candidate/seed_20261206.json`. |
| 9 | `limited_seed_20261207.log` | Completed and retained as `candidate/seed_20261207.json`. |

All jobs were sequential; no model process was run concurrently with another. The failed serialization attempts did not write checkpoint files. Both final raw JSONs report `checkpoint_loaded=false`, `checkpoint_written=false`, all anchors present, 16 waves, and 20 crossed rows. Successful runtime was 35.36 s and 43.85 s, with logged peaks 1.72 GB and 1.73 GB respectively.

The cap exceedance means this report is **PARTIAL**. Natural recovery (D) and the telemetry regression follow-up (F) were not run after the eighth launch. No production changes were made to compensate.
