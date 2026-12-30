# HDC37 — exact packed integer full-vocabulary contraction

4 fresh seeds × 9 panels × 8 queries, **5,230,176** scores exact against independent established expanded HDC36 scorer; 48 additional extreme signed int16 tensor tests exact. New kernel pushes source signed permutation onto trace once and builds 8-bit signed-sum lookup; rank1 is also strong packed baseline. No approximate candidate pruning or codebook substitution. Actual CPU wall durations (median per query, milliseconds, 32 queries/condition):

| Vocab | Shape | Prior expanded | Exact packed LUT |
|---:|---|---:|---:|
|128|4096|6.514|1.341|
|128|64×64|1.072|0.501|
|128|16³|1.408|0.622|
|4096|4096|695.529|8.594|
|4096|64×64|35.599|2.947|
|4096|16³|26.797|3.093|
|50257|4096|5811.280|44.346|
|50257|64×64|381.664|23.845|
|50257|16³|381.021|29.768|

At full V equal trace 8192 B, packed rank2 item book 804,112 B vs full MAP 25,731,584 B; rank3 301,542 B. Against **optimized packed baseline** 44.346→23.845 ms (1.86×) rank2, 44.346→29.768 ms (1.49×) rank3. Previous reference is especially expensive due to integer expansion — do not present its 130× improvement as a production speedup. Approximate logical fixed LUT+trace working storage 540,680/540,932/541,760 B, output 201,028 B at full V. The prior expanded candidate int32 arrays alone would be about 823 MB/25.7 MB/9.65 MB; intermediate arrays additional. Actual process RSS not measured. Benchmarks used one worker with ongoing native jobs on same host; timing not isolated hardware metrology. Full native vocabulary is a **size match only**, synthetic integer traces, no actual speech/logit/energy claim. HDC38 shows factorized near-neighbour tail hazard; use banked design HDC39 to reduce it. The exact kernel is a candidate research component, no default change.
