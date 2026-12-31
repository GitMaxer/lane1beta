# P194 — Minimal reviewable runtime patch artifact

`scalable_events_population.patch` adds exact final population normalization and its local VJP to existing supported paths; it does not change validation of supported architectures or actual forward native SLL. Base SHA pinned in `base_sha.txt`. `git apply --check` passes against exact Wave16 runtime, compiled temporary patched file, 3/3 tests against patched module (zero/subthreshold, normalized and near threshold). Initial test collection used a relative import not available in sparse checkout; replaced with direct in-memory application of patch and validated actual patched functions.

P189 and P191 actual mathematical gates both passed. P190 actual full representation/mesh training still pending. **Patch not applied to runtime or defaults.** Additional actual eventless and malformed-source guard P196 running.
