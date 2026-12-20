# SPEECH-010 post-run harness erratum

The only model-job attempt failed after the first actual tiny Mesh replay and the disposable SLL learning call. The assertion requiring the disposable Mesh zonal weights to equal their pre-learning values was invalid: the existing SLL path invokes CorticalSynapticMesh.learn(), which is expected to update both zone_connection_weights and recurrent_connection_weights.

The corrected lab runner snapshots initial Z/R before that call and rebuilds all read-only scoring branches from those copies. It also appends baseline, credit, candidate-trace, and each counterfactual result as separate durable JSONL records. The exact executed runner is preserved in run_speech010_job01.py; its SHA-256 is recorded in provenance.json. The corrected runner was only compiled and run through pure/mock tests; it was not given another model job.

No production code, weights, checkpoint, physiology, or event gate changed. The single-job allowance was consumed, so this erratum is not followed by another SPEECH-010 launch.
