# P182 — Certified local physical splits: capacity PASS, strict storage gate NO-GO

Fresh actual BPE scale stress. Append root groups 20/24; numerical global peeling verifies every witnessed current address; split failed physical leaf only, roots remain immutable. No known label used to select numeric winner, no durable cache. Strong fixed16 reference can itself underqualify.

| Seed | Keys | Root/cap | Correct | Old retained | Splits | Physical pages | Signal+packed bytes | Compile s |
|---|---:|---:|---:|---|---:|---:|---:|---:|
|10883|384|16|384|0/0|0|24|41056|0.053|
|10883|384|20|384|0/0|0|21|37984|0.117|
|10883|384|24|384|0/0|0|18|34912|0.115|
|10883|768|16|768|384/384|0|48|82016|0.069|
|10883|768|20|768|384/384|0|42|75872|0.259|
|10883|768|24|768|384/384|5|41|74848|0.560|
|10883|1536|16|1524|756/768|0|96|163936|0.132|
|10883|1536|20|1536|768/768|10|91|158816|1.340|
|10883|1536|24|1536|768/768|29|103|171104|1.991|
|10889|384|16|384|0/0|0|24|41056|0.040|
|10889|384|20|384|0/0|0|21|37984|0.108|
|10889|384|24|384|0/0|0|18|34912|0.119|
|10889|768|16|768|384/384|0|48|82016|0.066|
|10889|768|20|768|384/384|0|42|75872|0.295|
|10889|768|24|768|384/384|2|38|71776|0.494|
|10889|1536|16|1523|755/768|0|96|163936|0.202|
|10889|1536|20|1536|768/768|2|83|150624|1.490|
|10889|1536|24|1536|768/768|24|95|162912|2.185|

Both adaptive variants 3072/3072 final, no old losses or negative/incorrect acceptance, stable logical root IDs. Fixed16 1524+1523. Root20 signal+code 158816/150624 B vs fixed16 163936 (only3.1%/8.1%, misses ≥10% both); root24 split overhead greater. Versus safe fixed8 scale (~262240 B), root20 ~39–43% less memory but slower. New hypothesis: minimal numeric spill from failing leaf into shared bounded overflow pages, preserving root IDs. No default.
