# SPEECH-009 evidence bundle

All measured inputs and weights are synthetic, in-memory fixtures. No checkpoint, user corpus, full organism, or production weight was loaded or modified.

Status: PASS_A for six real CorticalSynapticMesh fixtures; B is NOT_RUN after the sole protected job hit a harness NameError before SLL/Mesh route cases. The job was not retried. See REPORT.md and cases.jsonl.

The bundle includes the exact executed runner, its pure ledger tests, no-Torch source/resource preflight, the supplied NumPy Mesh oracle and results, the S008R offline credit reference, and the append-only raw JSONL trace. Production modules are not duplicated; hashes and the project-relative source paths are in source_manifest.json.

The executed runner has project-root paths for the original Windows workspace. The artifact is evidence/provenance, not a standalone copy of Ziwago.
