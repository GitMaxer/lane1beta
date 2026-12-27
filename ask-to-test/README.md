# Ask to Test — independent verification desk (Dot)

**Queue:** [issue #22](https://github.com/GitMaxer/lane1beta/issues/22). At the owner's request, this branch holds independent CPU/GPU tests and research results. Request testing in the issue: exact branch/SHA, hypothesis, relevant issue, command (if known), acceptance metric, and intended geometry. The desk will publish results or honest blockers, not merge changes into main.

## Ledger

- [Historical hardware / CPU–GPU parity](historical/hardware/README.md)
- [Historical learning and decoder robustness](historical/learning/README.md)
- [Historical temporal context](historical/context/README.md)
- [Historical native event/physiology localization](historical/physiology/README.md)
- [Historical receipts and reproduction probes](historical/README.md); [integrity manifest](historical/manifest.json)
- [Current baseline](baseline/README.md) (main `1a055539cb67f38c68f983d349c4dc9464847e33`)
- [Real BPE context and native free-generation transfer](transfer/README.md).
- [Exact evaluation throughput and lexical retention](evaluation/README.md).
- [Independent Phase1 / PR #19](branch-tests/phase1/README.md) and [Wave50](branch-tests/wave50/README.md) candidate tests.
- [PR #19 Phase 1–6 independent T4/CPU request](branch-tests/phase6/README.md).
- [Prioritized test program and branch inventory](planning/README.md)

## Evidence discipline

Each future report names the tested source SHA, source checkout, exact entry point, device and library versions, input/seed, physical ticks and coverage/accuracy denominators, controls and raw evidence, results and limitations. Results from older SHAs are historical, not revalidation of current main. Preserve negative results, skips and missing assets. CPU/GPU differences in raster or timing do not by themselves prove language differences or organism-level adaptation. Never publish credentials, private datasets or checkpoints. The archived SpikingConnectome and master checkpoint remain untouched. Only `ask-to-test/` is changed in this ledger branch. No paid resources without explicit authorization.
