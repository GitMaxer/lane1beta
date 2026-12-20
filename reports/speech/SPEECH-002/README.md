# SPEECH-002 evidence bundle

Start with `REPORT.md`, then `summary.json` and `loader_memory_map.md`.

- `checkpoint_status=BLOCKED_RESOURCE`: the known full-organism constructor peak exceeded the safe Job Object cap; no checkpoint restore or trained-weight generation was attempted.
- The tiny protocol uses an isolated synthetic fixture and current training API. It is not language-quality evidence.
- `metrics.jsonl` separates teacher-forced scoring, training receipts and free-run records. `tiny_learning_curve.jsonl` contains per-seed train/held-out results at each scheduled point. `trace.json` stores naturally observed eventless traces.
- `seed_*.json` files are raw diagnostic outputs. The two limited-run logs and checkpoint layout output reproduce the measurements.
- No checkpoint binary, user dialogue, or production source changes are included.
