# SPEECH-014 evidence bundle

This bundle records the isolated SPEECH-014 runtime experiment. `REPORT.md` is the human-readable result. `output/model_job_01/cases.jsonl` is the append-only raw trace; `output/derived_summary.json` is derived from it by `summarize_speech014.py` using only the Python standard library.

The exact executed lab sources are copied under `output/executed_sources/`; hashes are in `output/execution_source_hashes.json`. The original task, pinned dependency chain, mock runs, preflight logs, test outputs, resource log and single-job ledger are retained. The Python virtual environment and all checkpoints are intentionally excluded.

The SHA-256 manifest at `evidence_manifest.json` covers every other file in the bundle. `SPEECH-014_evidence.zip.sha256` beside the archive authenticates the complete ZIP.
