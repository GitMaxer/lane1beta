# SPEECH-006R — recovery run report

**Status: `CANDIDATE_EVENT_OBSERVED_SELECTED_INVENTORY`.** Exactly one model-job ran and exited 0 in 32.47 s, within the 120-second watchdog. C0→C48 training used the tiny synthetic fixture, followed by one continuous `ZERO_INPUT_LIVING_TICK` trajectory at 0/16/64/128 ms. This is intermittent teacher-forced Mesh-event availability on one case and seed; it is **not useful free-run speech** and does not prove full learned-state invariance.

## Resource gate and execution

The PowerShell `ComputerInfo` type was unavailable; its incomplete zero-valued result was discarded. The gate uses the successful `GlobalMemoryStatusEx` read, the same Windows API used by the copied limiter. Immediately before launch (2026-12-07T11:18:22Z UTC): total RAM 17,111,343,104 bytes; available 8,781,389,824; cap under unchanged 55/40/40 policy **3,512,555,929 bytes (3.513 GB decimal)**, above the 2,000,000,000-byte gate. The limiter independently recalculated the cap as 3.51 GB and measured a **1.10 GB peak**; CPU cap 40% (6/16 logical processors). CPU-only, one Torch thread. No checkpoint was loaded or written; no retry occurred.

The local copy of `tools/limited_run.py` received a fail-closed `--min-cap-bytes=2000000000` guard; it does not raise or otherwise change resource limits. A one-shot external watchdog supervised the limiter for 120 s. Production was not edited.

## Protocol and results

- Exact pinned BA44 assets were present and hash-verified: verb lexicon `bfc5d7e57fd48b30d673f152d50e1b6343e15484b2802e6bc06bec00c52ff88e`; frame policy `82c994c35418693d25c981582323224a43bdd7bb6038b1ddb28853ba76a87afe`.
- Dataset SHA-256 `c4f3577e09f38e6c6803070d212bc04b881c801795c442542e0e44a5b47a3a3c`; seed 20261206; held-out case `ho_8_9_10`. Training completed **16 waves, 48 target attempts, 24 token updates**; the wave telemetry counted 508 zonal spikes.
- C0 had 1 eventful content target out of 3 (rank 4, NLL 2.8324). C48 had **0/3 content and 0/1 EOS events**. C0/C48 common scored support was zero, so their NLL difference is undefined. R0 reproduced the eventless C48 baseline.

| Recovery time | Eventful content | Content top-1 correct | EOS event | Observation |
|---:|---:|---:|---:|---|
| 0 ms | 0/3 | 0/3 | no | R0 remains eventless |
| 16 ms | 2/3 | 0/3 | yes, not correct | Events return transiently; target top-1 does not |
| 64 ms | 0/3 | 0/3 | no | Availability disappears again |
| 128 ms | 2/3 | 1/3 | no | One content target reaches rank 1; EOS remains eventless |

Every horizon matched physical time, chemistry tick, and cortex tick (1 ms per tick). Chemistry remained `awake`; replay was empty and no sleep/replay event occurred. DA phasic and NE fell while ACh and adenosine rose; event availability was non-monotonic. Selected durable tensor-group and language-memory hashes stayed constant. Runtime, selected-weight, and physiology rollback checks passed for all probes; RNG rollback covers the S004 Python/NumPy/global-Torch/temporal-generator subset only, not every internal RNG. Inventory coverage is selected-path only, so whole-organism learned-state immutability is not established.

At 64/128 ms, the last living-tick telemetry reports `zonal_spike_count=0` while one Mesh-valid event frame is present; endpoint zone snapshots also show a nonzero spike fraction in one zone. Preserve this as a measurement-path discrepancy; do not treat tick spike count and Mesh-event flag as interchangeable.

## Interpretation and limits

The eventless C48 baseline was reproduced; some teacher-forced Mesh/decoder events reappeared at 16 and 128 ms without changes in the selected durable weights or language-memory ledger. The return is intermittent: it vanishes at 64 ms, and the 128 ms EOS target remains eventless. This is a **candidate reversible state-availability effect** in the tiny setup, not stable recovery or proof of a single physiological cause. Free-run was not run; useful generation is unconfirmed. One seed/case only. `SPEECH-007` was not started.

## Artifacts

- Compact metrics: `review_compact_20261207T1115Z.jsonl`
- Target rows: `review_run_20261207T1115Z_targets.jsonl`
- Raw runner JSONL: `review_run_20261207T1115Z.jsonl`
- Resource preflight and limiter output: `resource_preflight_20261207T1115Z.json`, `limited_run_20261207T1115Z.log`
- Watchdog stdout and one-job ledger: `watchdog_20261207T1115Z.log`, `launch_ledger_20261207T1115Z.jsonl`
