# V481 Actual native durable owner history: distinct process restart and exact continuation

Actual native isolated GenesisSynapse owners, 32 total, source inventory pinned. Producer process PID 11 wrote full and split authenticated data-only archives; separately started verifier PID 16 reads actual files under trusted manifest SHA e9ae97f7d362aee7a59855dfaa2094b2284b877e6873419f17c9667276fbdab0. First read includes file bytes, outer/component digests, metadata and chosen post-morph frame restore. Random seek times use initialized reader. OS page cache not cleared; no cold-disk or end-to-end startup speed claim. Each actual selected archived checkpoint before and after real aging/prune/regrowth independently restored in new native receiver and exact subsequent drive/step full native hash compared with original physically executed continuation. Wrong owner scope refused. Equal envelope format includes caller scope, original frame inventory and component SHA. No pickle. Not full organism, GPU or RAM claim. Predecessor caller scope seed/record ID/initial native SHA (--legacy-scope); trusted producer manifest separately binds source inventory and input hash. Subsequent independent reserves explicitly include input and inventory SHA in scope.

|Width|Format|Owners|Serialized B|Median encode ms|Median fsync write ms|Median first read/frame ms|Median random seek ms|Exact seeks|Exact next native continuations|Actual prune/sprout|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|64|full|16|454,110|40.62|0.14|2.66|1.42|208|192|1632/1632|
|64|split|16|395,375|40.79|0.13|3.03|1.77|208|192|1632/1632|
|128|full|16|701,206|49.00|0.14|3.17|1.76|208|192|3264/3264|
|128|split|16|579,004|48.33|0.15|3.91|2.28|208|192|3264/3264|

[ZipLLM](https://arxiv.org/abs/2505.06252) and [LMC](https://arxiv.org/abs/2505.09810) motivate exact dedup/reference archive. Independent native implementation, not paper reproduction.

[Machine-readable evidence](summary.json). Research-only; no main/default change.
