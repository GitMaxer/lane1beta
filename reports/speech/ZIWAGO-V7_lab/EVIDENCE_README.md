# Ziwago V7 evidence bundle

This bundle contains the V7 production source snapshot and independently applicable patches, the three-seed query-preparation comparison with post-generation rescores, and the isolated plus full-request SLL pooling measurements.

No checkpoint was loaded, and neither SLL learning nor Mesh learning was called. The full-request pooling timing uses 24 prompt-only requests; the target text was not passed to the generator. V6 TRAIN traces 009–011 are included with SHA-256 values checked against the original V6 manifest.

Read `V7_DECISION.md` for the acceptance result and `V7_REPRODUCIBILITY.md` for the run configuration and limits. The earlier `ZIWAGO-V7_evidence.zip` remains preserved separately; this archive has a new name and an internal SHA-256 manifest.

The recorded result is mixed: query preparation did not meet its development selection threshold, while pooling passed the measured long-window latency and parity criteria. Both switches remain opt-in with production defaults unchanged.
