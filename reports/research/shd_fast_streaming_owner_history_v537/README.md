# V537 Actual native streaming history byte-identical to batch and independent restart

Actual separate same-input native streaming and batch owner arms, real source and identical topology/continuation receipts. 40 isolated owners each branch, separately restarted native verification from atomic artifacts. Streaming retains encoded payloads, bounded previous-frame raw and metadata, not full old native tensor trees. Byte comparison is logical batch partial tensors+resource archive vs streaming serialized final envelope+previous raw, not peak memory/RSS or whole organism. Encoded envelopes byte-identical to batch. Actual source-only per-owner capture cost is separate; encode timing streaming append+seal vs batch packing after acquisition. Conservative bound mode avoids whole component hashes per append; exact final seal, fallback exact check near cap. Final raw metadata upper bound avoids repeated metadata compression below safe cap. Same final exact archive SHA as V532/V533.

|Width|Format|Owners|Batch retained logical B|Stream retained logical B|Final encoded B|Median stream encode ms|Median batch pack ms|Actual next continuations|
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|64|full|20|37,087,980|2,816,209|741,969|103.72|81.25|360|
|64|split|20|37,087,980|2,598,786|615,486|93.14|75.01|360|
|128|full|20|74,150,060|5,249,876|1,112,276|108.89|91.48|360|
|128|split|20|74,150,060|4,858,005|878,065|99.26|82.44|360|

[ZipLLM](https://arxiv.org/abs/2505.06252) and [LMC](https://arxiv.org/abs/2505.09810) motivate bounded streaming exact state; independent implementation.

[Machine-readable evidence](summary.json). Research only; no main/default change.
