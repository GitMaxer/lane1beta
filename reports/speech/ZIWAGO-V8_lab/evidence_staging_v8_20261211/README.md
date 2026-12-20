# Ziwago V8 evidence bundle

This bundle contains the original V8 package files covered by its SHA256SUMS, the dendrite candidate sources as applied only in `project_overlay`, raw protected-run logs, per-seed weights and generation JSONL, and independent rescoring.

Reproduction environment: project Python 3.14.6; run all model jobs through `tools/limited_run.py --ram-pct 13 --cpu-pct 30`. The full project is not bundled. V6/V2 assets and the isolated environment remain in the project workspace and were read-only during this experiment.

`DECISION.md` gives the protocol, observed strings, aggregate metrics, resource profile, and integration decision. `integrity_checks.json` records package and production source SHA checks.
