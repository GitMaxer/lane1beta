# Y259 · Streaming compact cohort reuse proof

Y258's additional serialized receipt/page manifest duplicates already retained cohort receipts. Instead stream length-prefixed canonical per-key records into a SHA-256 commitment; derive the fit/validation key lists from the sealed original cohort counts and receipt order. Current Atlas inventory and exact page-byte digests are rechecked on every refresh. Same owner, width, seed and predicates; if the commitment differs, run complete current Y254 validation. No stale or factual authority.

72 paired actual M refresh cases (18 fresh owners ×2 source revisions ×two contexts): 36 protected reuse and 36 affected full fallback, all exact agreement with Y258 on joint/count/statistics/qualification. Two local tests include actual corrected and untouched scopes, new conflict, rehashed altered payload and altered commitment refusal.
- Additional serialized proof bytes, excluding shared learned plan and its witness inventory: median 56,687/102,063/170,955 bytes at 32/96/192 fit entities → **135 bytes** at all three loads (SHA-256 manifest + own issued seal). This is not a reduction in total journal/M or original witness data.
- Median speed ratio vs Y258 across both paths 1.12×/1.12×/1.27×; protected reuse 1.20×/1.30×/1.33×. Matched CPU timing under concurrent native research only.
- Cryptographic commitment equality, not a proof of real-world source authenticity; changed content always revalidated and definitive revocation refused.

Reproduce: `OPENBLAS_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.yellow.y259.test_compact`; `python -m experiments.knowledge_core_unification.yellow.y259.benchmark /tmp/y259.json`. [Raw data](results.json).
