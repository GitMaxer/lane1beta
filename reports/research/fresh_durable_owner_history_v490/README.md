# V490 Actual native durable owner history: distinct process restart and exact continuation

Actual native isolated GenesisSynapse owners, 40 total, source inventory pinned. Producer process PID 6 wrote full and split authenticated data-only archives; separately started verifier PID 10 reads actual files under trusted manifest SHA bc79b77870e787fb2092e0fd09f4badce1624caa0d9c4ccf5af75dfc0fdf60b7. First read includes file bytes, outer/component digests, metadata and chosen post-morph frame restore. Random seek times use initialized reader. OS page cache not cleared; no cold-disk or end-to-end startup speed claim. Each actual selected archived checkpoint before and after real aging/prune/regrowth independently restored in new native receiver and exact subsequent drive/step full native hash compared with original physically executed continuation. Wrong owner scope refused. Equal envelope format includes caller scope, original frame inventory and component SHA. No pickle. Not full organism, GPU or RAM claim. Fresh official held-out split records; source ID plus actual input and inventory SHA bound to scope, disjoint scanner provenance V488/V489.

|Width|Format|Owners|Serialized B|Median encode ms|Median fsync write ms|Median first read/frame ms|Median random seek ms|Exact seeks|Exact next native continuations|Actual prune/sprout|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|64|full|20|565,559|42.90|0.15|3.33|1.82|260|240|2040/2040|
|64|split|20|495,627|39.79|0.14|4.03|2.37|260|240|2040/2040|
|128|full|20|871,938|47.17|0.16|3.66|2.22|260|240|4080/4080|
|128|split|20|723,317|46.14|0.15|4.77|2.98|260|240|4080/4080|

[ZipLLM](https://arxiv.org/abs/2505.06252) and [LMC](https://arxiv.org/abs/2505.09810) motivate exact dedup/reference archive. Independent native implementation, not paper reproduction.

[Machine-readable evidence](summary.json). Research-only; no main/default change.
