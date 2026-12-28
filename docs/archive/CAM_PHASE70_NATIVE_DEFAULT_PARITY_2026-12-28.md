# CAM LXX: cumulative default-path parity against the ten-hour cycle start

**Cross-source engineering gate, not evidence that experimental modes are safe when all enabled.** Compare exact cycle-start research commit `b154c59121b078914c11ced091f4d3063bc73285` against pre-LXX research HEAD `aa05c91d7c1740f99dcbcf453bceea21f61f14bc` (LXIX). Main is not the baseline or modified by this experiment. Cycle-start code was extracted read-only; the exact same external probe and fixture code ran in six separate single-thread CPU PyTorch processes, sequential AB / BA / AB with no concurrent heavy CPU trial. Ordinary train_wave calls use native defaults, no experimental training, compression, replay or retrieval scope enabled. Native-policy evaluation uses the same pre-existing evaluation harness on both versions.

| Seed | Order | Actual training ticks per arm | Actual evaluation ticks per arm | Training time baseline→current | Evaluation time baseline→current |
|---|---|---:|---:|---:|---:|
|523|AB|312|259|8.186→8.467s (+3.43%)|21.021→20.985s (−0.17%)|
|541|BA|312|258|8.294→8.352s (+0.70%)|20.144→21.070s (+4.59%)|
|547|AB|312|258|8.798→8.480s (−3.61%)|20.137→20.506s (+1.83%)|

**Exact comparison:** all three seeds have identical initial runtime hash, ordinary training receipts (except elapsed seconds), 936 matched physical training ticks per arm (1,872 total), 775 matched evaluation ticks per arm (1,550 total), complete normalized post-training runtime hash, native conditional and free generation result trees, and settled protected-owner hash. Each restores its own exact raw evaluation anchor. The normalization is only observed_at wall records and declared process-local cache identity/version fields; all tensor values and RNG state remain included. An independent audit checks the allowed normalization paths and exact result/receipt comparisons.

Median paired training time ratio **1.0070** (+0.70%), evaluation ratio **1.0183** (+1.83%). With three small CPU fixtures the timing differences are within the observed few-percent variation; no claim of statistically established slowdown/speedup or whole-system/GPU/G3 parity. Evaluation includes existing source hash and audit overhead; timings are not isolated kernel benchmark. The intentional LXVI earlier-only actual spike credit bug fix changes behavior in formerly invalid larger cases; ordinary directly matched 2×128 fixtures here never imply the prior larger rejection was preserved. The most useful conclusion is that this particular accumulated default-off source evolution has not altered these observed ordinary native states and outputs.

Baseline runtime source SHA 41cf691f1ea042b044ee539a7d4c75e85d301392ef9b8b9b1f1071bad8297bd7; LXIX runtime source SHA facc52faa494d5b0194d59aad816c8debf1e54f6d824a0d9f323490a59b988b7. [Raw paired results](cam_phase70_native_default_parity_2026-12-28.json.gz) SHA 523e3d973559b02b3fd2680faae292fb40705264500237107f0fe6326dd86a10; [independent audit](cam_phase70_native_default_parity_audit_2026-12-28.json) SHA 5c22c2aec42987a4fdd62fc8c72ae5459305fd12e14379ce27f901610a61097f.

Reproduction: provided `tools/probes/cam_phase70_benchmark.sh BASELINE_TREE CANDIDATE_TREE NEW_OUTPUT_DIR` uses identical external candidate probe in both existing checkouts and invokes the independent audit. This phase changes only probes and archived evidence, no runtime source. Python compilation and shell syntax verified. The exact same runtime source already passed LXIX CPU contract + CAM 3,403 tests (8 skipped, 15 subtests) and NightLab/native generation 1,007 separate tests; these were not rerun or counted as new tests by this documentation/probe-only phase. The new GitHub commit will receive its own CI.

G3_tested=false; release_permitted=false.
