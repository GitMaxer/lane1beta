# V482 Actual native durable owner history: distinct process restart and exact continuation

Actual native isolated GenesisSynapse owners, 32 total, source inventory pinned. Producer process PID 10 wrote full and split authenticated data-only archives; separately started verifier PID 20 reads actual files under trusted manifest SHA 51b95df60dbb7e501eee24e72a57ce8805bceb47ca3cd506aff9d47dfc8b534b. First read includes file bytes, outer/component digests, metadata and chosen post-morph frame restore. Random seek times use initialized reader. OS page cache not cleared; no cold-disk or end-to-end startup speed claim. Each actual selected archived checkpoint before and after real aging/prune/regrowth independently restored in new native receiver and exact subsequent drive/step full native hash compared with original physically executed continuation. Wrong owner scope refused. Equal envelope format includes caller scope, original frame inventory and component SHA. No pickle. Not full organism, GPU or RAM claim. Predecessor caller scope seed/record ID/initial native SHA (--legacy-scope); trusted producer manifest separately binds source inventory and input hash. Subsequent independent reserves explicitly include input and inventory SHA in scope.

|Width|Format|Owners|Serialized B|Median encode ms|Median fsync write ms|Median first read/frame ms|Median random seek ms|Exact seeks|Exact next native continuations|Actual prune/sprout|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|64|full|16|633,645|68.09|0.30|2.97|1.35|304|288|1632/1632|
|64|split|16|511,530|58.26|0.24|3.31|1.75|304|288|1632/1632|
|128|full|16|971,004|72.13|0.39|3.70|1.76|304|288|3264/3264|
|128|split|16|739,554|73.87|0.33|4.03|2.28|304|288|3264/3264|

[ZipLLM](https://arxiv.org/abs/2505.06252) and [LMC](https://arxiv.org/abs/2505.09810) motivate exact dedup/reference archive. Independent native implementation, not paper reproduction.

[Machine-readable evidence](summary.json). Research-only; no main/default change.
