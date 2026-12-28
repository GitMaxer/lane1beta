# V538 Actual native streaming history byte-identical to batch and independent restart

Actual separate same-input native streaming and batch owner arms, real source and identical topology/continuation receipts. 40 isolated owners each branch, separately restarted native verification from atomic artifacts. Streaming retains encoded payloads, bounded previous-frame raw and metadata, not full old native tensor trees. Byte comparison is logical batch partial tensors+resource archive vs streaming serialized final envelope+previous raw, not peak memory/RSS or whole organism. Encoded envelopes byte-identical to batch. Actual source-only per-owner capture cost is separate; encode timing streaming append+seal vs batch packing after acquisition. Conservative bound mode avoids whole component hashes per append; exact final seal, fallback exact check near cap. Final raw metadata upper bound avoids repeated metadata compression below safe cap. Same final exact archive SHA as V532/V533. Exact detached main 5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f, zero tracked diff, same actual archive SHA.

|Width|Format|Owners|Batch retained logical B|Stream retained logical B|Final encoded B|Median stream encode ms|Median batch pack ms|Actual next continuations|
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|64|full|20|25,270,036|2,597,208|522,968|57.04|47.64|240|
|64|split|20|25,270,036|2,422,686|459,674|50.26|46.05|240|
|128|full|20|50,500,884|4,923,200|785,600|69.11|59.19|240|
|128|split|20|50,500,884|4,595,982|664,522|60.96|55.76|240|

[ZipLLM](https://arxiv.org/abs/2505.06252) and [LMC](https://arxiv.org/abs/2505.09810) motivate bounded streaming exact state; independent implementation.

[Machine-readable evidence](summary.json). Research only; no main/default change.
