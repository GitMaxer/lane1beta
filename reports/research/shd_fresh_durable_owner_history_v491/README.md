# V491 Actual native durable owner history: distinct process restart and exact continuation

Actual native isolated GenesisSynapse owners, 40 total, source inventory pinned. Producer process PID 6 wrote full and split authenticated data-only archives; separately started verifier PID 11 reads actual files under trusted manifest SHA a87863b1b520fff0ef2d9dc73628cc735bda0a91734f33fff33941159eb3dd28. First read includes file bytes, outer/component digests, metadata and chosen post-morph frame restore. Random seek times use initialized reader. OS page cache not cleared; no cold-disk or end-to-end startup speed claim. Each actual selected archived checkpoint before and after real aging/prune/regrowth independently restored in new native receiver and exact subsequent drive/step full native hash compared with original physically executed continuation. Wrong owner scope refused. Equal envelope format includes caller scope, original frame inventory and component SHA. No pickle. Not full organism, GPU or RAM claim. Fresh official held-out split records; source ID plus actual input and inventory SHA bound to scope, disjoint scanner provenance V488/V489.

|Width|Format|Owners|Serialized B|Median encode ms|Median fsync write ms|Median first read/frame ms|Median random seek ms|Exact seeks|Exact next native continuations|Actual prune/sprout|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|64|full|20|793,556|62.15|0.29|3.85|1.66|380|360|2040/2040|
|64|split|20|639,645|64.29|0.28|4.48|2.22|380|360|2040/2040|
|128|full|20|1,215,692|61.01|0.34|3.79|1.93|380|360|4080/4080|
|128|split|20|926,581|55.83|0.28|5.28|2.97|380|360|4080/4080|

[ZipLLM](https://arxiv.org/abs/2505.06252) and [LMC](https://arxiv.org/abs/2505.09810) motivate exact dedup/reference archive. Independent native implementation, not paper reproduction.

[Machine-readable evidence](summary.json). Research-only; no main/default change.
