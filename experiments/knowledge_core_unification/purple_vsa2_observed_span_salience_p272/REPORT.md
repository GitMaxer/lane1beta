# P272 — Observed-source M independently improves margin, but raises unknown similarity
80 unique unlabeled reference documents, 72 observed lexical atoms; duplicates do not update M; revocation and stale/forged receipt guards, 2/2 unit tests. Same actual 169 token vectors, unchanged operators and source owner; zero physical ticks. 80 held cross-form retrieval, exposed P267 cohort.

| view | correct | median margin | minimum margin | max unknown similarity | reverse exact |
|---|---:|---:|---:|---:|---:|
| span-balanced64 |78/80|.1249|−.0154|.4703|3|
| observed M salience64 |80/80|.3519|.0740|.6785|3|
| exact sparse |80/80|.1175|.0232|.1527|0|
| observed M sparse |80/80|.3197|.1159|.4823|0|

**Conditional representation gain, not authority**: independently changing M counts improves cross-form robustness/margins without changing token vectors Θ; order ambiguity remains and unknown sources become more similar. No new fact or semantic learning, no default. Keep exact source evidence and independent novelty calibration; preserve the strong unweighted sparse retrieval as safety comparator. Independent fresh data necessary.
